import json
import logging
import random
from typing import Callable

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedModel
from torch.nn.functional import log_softmax

logger = logging.getLogger(__name__)

def tokenize_prompt_and_output(prompt_strs, output_strs, tokenizer):
    # Batch-encode prompts and outputs in two calls instead of 2*N individual
    # calls, which avoids Python-loop overhead for large rollout batches.
    prompt_ids_list = tokenizer(
        list(prompt_strs), add_special_tokens=True
    )["input_ids"]
    output_ids_list = tokenizer(
        list(output_strs), add_special_tokens=False
    )["input_ids"]

    tokenized_values = []
    masks = []
    for p_ids, o_ids in zip(prompt_ids_list, output_ids_list):
        combined = torch.tensor(p_ids + o_ids, dtype=torch.long)
        tokenized_values.append(combined)
        mask = torch.arange(len(p_ids) + len(o_ids)) >= len(p_ids)
        masks.append(mask)

    padded_values = pad_sequence(tokenized_values, batch_first=True, padding_value=tokenizer.pad_token_id)
    padded_masks = pad_sequence(masks, batch_first=True, padding_value=False)
    return {
        "input_ids": padded_values[:, :-1],
        "labels": padded_values[:, 1:],
        "response_mask": padded_masks[:, 1:],
    }


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    max_val = torch.amax(logits, dim=-1).unsqueeze(-1)
    Z = torch.sum(torch.exp(logits - max_val), dim=-1, keepdim=True)
    exp_val = torch.exp(logits - max_val)
    log_Z = logits - max_val - torch.log(Z)
    return -torch.sum(exp_val * log_Z, dim=-1) / Z.squeeze(-1)


def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool=False,
) -> dict[str, torch.Tensor]:
    logits = model(input_ids).logits                          # (B, S, V)
    lp = log_softmax(logits, dim=-1)                          # (B, S, V)
    log_probs = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  # (B, S)
    result = {"log_probs": log_probs}
    if return_token_entropy:
        result["token_entropy"] = compute_entropy(logits)
    return result

def masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    normalize_constant: float,
    dim: int | None = None,
) -> torch.Tensor:
    masked_tensor = mask * tensor
    summed_tensor = torch.sum(masked_tensor, dim =dim)
    return summed_tensor / normalize_constant


def sft_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    normalize_constant: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    loss = -torch.sum(policy_log_probs * response_mask, dim=-1).mean() 
    scaled_loss = loss / (gradient_accumulation_steps * normalize_constant)
    scaled_loss.backward()
    return scaled_loss, {"loss": loss.item(), "effective_size": torch.sum(response_mask).item()}


def _load_gsm8k_examples(data_path: str, num_examples: int, seed: int = 42) -> list[dict]:
    """Load and randomly sample examples from a GSM8K JSONL file."""
    examples = []
    with open(data_path) as f:
        for line in f:
            examples.append(json.loads(line))
    rng = random.Random(seed)
    return rng.sample(examples, min(num_examples, len(examples)))


def _extract_gsm8k_answer(answer_str: str) -> str:
    """Extract the numeric answer after '####' in a GSM8K answer string."""
    if "####" not in answer_str:
        return answer_str.strip()
    return answer_str.split("####")[-1].strip()


def _compute_response_entropy(
    model: PreTrainedModel,
    prompt_ids: torch.Tensor,
    response_ids: torch.Tensor,
) -> float:
    """Run a forward pass over [prompt | response] and return the mean per-token
    entropy restricted to response positions."""
    full_ids = torch.cat([prompt_ids, response_ids], dim=-1).unsqueeze(0)
    with torch.no_grad():
        logits = model(full_ids).logits  # (1, S, V)
    response_len = response_ids.shape[0]
    # logit[t] predicts token t+1; response tokens start at index len(prompt).
    response_logits = logits[0, -(response_len + 1) : -1, :]  # (response_len, V)
    token_entropies = compute_entropy(response_logits)         # (response_len,)
    return token_entropies.mean().item()


def log_generations(
    model: PreTrainedModel,
    tokenizer,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompt_template: str,
    val_data_path: str = "data/gsm8k/test.jsonl",
    num_examples: int = 16,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    seed: int = 42,
) -> dict[str, float]:
    """Generate responses for a sample of GSM8K validation examples and log
    per-example details together with aggregate statistics.

    For each example the following are logged:
        - Input prompt
        - Generated response
        - Ground-truth answer
        - Reward breakdown (format_reward, answer_reward, reward)
        - Average token entropy of the response

    Aggregate statistics returned (and emitted at INFO level):
        - mean_reward, mean_format_reward, mean_answer_reward
        - mean_response_length
        - mean_response_length_correct
        - mean_response_length_incorrect

    Args:
        model: HuggingFace model to generate from (already on the correct device).
        tokenizer: Matching tokenizer.
        reward_fn: Callable(response, ground_truth) -> dict with at minimum the
            keys "reward", "format_reward", "answer_reward".
        prompt_template: A format string with a ``{question}`` placeholder.
        val_data_path: Path to the GSM8K JSONL validation / test file.
        num_examples: Number of examples to sample for logging.
        max_new_tokens: Maximum new tokens generated per example.
        temperature: Sampling temperature; 0.0 means greedy decoding.
        seed: Random seed for reproducible example sampling.

    Returns:
        dict[str, float]: Aggregate statistics over the sampled examples.
    """
    model.eval()
    device = next(model.parameters()).device

    examples = _load_gsm8k_examples(val_data_path, num_examples, seed=seed)

    lengths_all: list[int] = []
    lengths_correct: list[int] = []
    lengths_incorrect: list[int] = []
    rewards: list[float] = []
    format_rewards: list[float] = []
    answer_rewards: list[float] = []

    for i, example in enumerate(examples):
        question = example["question"]
        ground_truth = _extract_gsm8k_answer(example["answer"])
        prompt = prompt_template.format(question=question)

        prompt_ids = torch.tensor(
            tokenizer.encode(prompt), dtype=torch.long, device=device
        )

        with torch.no_grad():
            output_ids = model.generate(
                prompt_ids.unsqueeze(0),
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                temperature=temperature if temperature > 0.0 else None,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        response_ids = output_ids[0, prompt_ids.shape[0]:]
        response = tokenizer.decode(response_ids, skip_special_tokens=True)
        response_length = int(response_ids.shape[0])

        reward_info = reward_fn(response, ground_truth)
        is_correct = reward_info.get("answer_reward", 0.0) > 0.0

        avg_entropy = _compute_response_entropy(model, prompt_ids, response_ids)

        rewards.append(reward_info.get("reward", 0.0))
        format_rewards.append(reward_info.get("format_reward", 0.0))
        answer_rewards.append(reward_info.get("answer_reward", 0.0))
        lengths_all.append(response_length)
        (lengths_correct if is_correct else lengths_incorrect).append(response_length)

        logger.info(
            "\n[Example %d/%d]\n"
            "  PROMPT            : %s\n"
            "  RESPONSE          : %s\n"
            "  GROUND TRUTH      : %s\n"
            "  format_reward     : %.2f | answer_reward : %.2f | total_reward : %.2f\n"
            "  avg_token_entropy : %.4f | response_length : %d tokens",
            i + 1,
            num_examples,
            prompt.strip(),
            response.strip(),
            ground_truth,
            reward_info.get("format_reward", 0.0),
            reward_info.get("answer_reward", 0.0),
            reward_info.get("reward", 0.0),
            avg_entropy,
            response_length,
        )

    def _safe_mean(lst: list) -> float:
        return sum(lst) / len(lst) if lst else float("nan")

    aggregated = {
        "mean_reward": _safe_mean(rewards),
        "mean_format_reward": _safe_mean(format_rewards),
        "mean_answer_reward": _safe_mean(answer_rewards),
        "mean_response_length": _safe_mean(lengths_all),
        "mean_response_length_correct": _safe_mean(lengths_correct),
        "mean_response_length_incorrect": _safe_mean(lengths_incorrect),
    }

    logger.info(
        "\n=== log_generations aggregate (n=%d) ===\n"
        "  mean_reward                    : %.4f\n"
        "  mean_format_reward             : %.4f\n"
        "  mean_answer_reward             : %.4f\n"
        "  mean_response_length           : %.1f tokens\n"
        "  mean_response_length_correct   : %.1f tokens\n"
        "  mean_response_length_incorrect : %.1f tokens",
        num_examples,
        aggregated["mean_reward"],
        aggregated["mean_format_reward"],
        aggregated["mean_answer_reward"],
        aggregated["mean_response_length"],
        aggregated["mean_response_length_correct"],
        aggregated["mean_response_length_incorrect"],
    )

    model.train()
    return aggregated
