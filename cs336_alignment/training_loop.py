from cs336_alignment.grpo_helpers import compute_group_normalized_rewards, compute_grp_clip_loss, compute_naive_policy_gradient_loss, compute_policy_gradient_loss, grpo_microbatch_train_step
from cs336_alignment.sft_helpers import get_response_log_probs, tokenize_prompt_and_output
from typing import Callable, Literal
import random
import torch
from torch.nn.utils import clip_grad_norm_
from transformers import PreTrainedModel
from vllm import LLM, SamplingParams
import logging
import wandb
logger = logging.getLogger(__name__)
import os
import json
from pathlib import Path
from tqdm import tqdm
from statistics import mean

PROMPTS_DIR = Path(__file__).parent / "prompts"

def load_r1_zero_prompt() -> str:
    return (PROMPTS_DIR / "r1_zero.prompt").read_text()

def load_policy_into_vllm_instance(policy: PreTrainedModel, llm: LLM):
    """
    Copied from https://github.com/huggingface/trl/blob/
    22759c820867c8659d00082ba8cf004e963873c1/trl/trainer/grpo_trainer.py#L670.
    """
    state_dict = policy.state_dict()
    llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    llm_model.load_weights(state_dict.items())




def evaluate_vllm(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: list[str],
    eval_sampling_params: SamplingParams,
    ground_truths: list[str],
    output_path: str,
    extra_fields: list[dict] | None = None,
) -> dict[str, float]:
    """
    Evaluate a language model on a list of prompts, compute evaluation metrics,
    and serialize results to disk.
    """
    assert len(prompts) == len(ground_truths), (
        f"Mismatch: {len(prompts)} prompts vs {len(ground_truths)} ground truths"
    )
    if extra_fields is not None:
        assert len(extra_fields) == len(prompts)

    logger.info("Generating responses for %d prompts...", len(prompts))
    raw_outputs = vllm_model.generate(prompts, eval_sampling_params)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    all_metrics: list[dict[str, float]] = []
    with open(output_path, "w") as fout:
        for i, (output, ground_truth) in enumerate(
            tqdm(zip(raw_outputs, ground_truths), total=len(prompts), desc="Scoring")
        ):
            prompt = output.prompt
            response = output.outputs[0].text
            metrics = reward_fn(response, ground_truth)
            all_metrics.append(metrics)
            row = {
                "prompt": prompt,
                "response": response,
                "ground_truth": ground_truth,
                "metrics": metrics,
            }
            if extra_fields is not None:
                row.update(extra_fields[i])
            fout.write(json.dumps(row) + "\n")

    aggregated: dict[str, float] = {}
    for key in sorted(all_metrics[0].keys()):
        aggregated[key] = mean(m[key] for m in all_metrics)
        logger.info("%s: %.4f", key, aggregated[key])

    return aggregated

def train_model(
    policy,
    llm,
    train_prompts: list[str],
    train_ground_truths: list[str],
    val_prompts: list[str],
    val_ground_truths: list[str],
    tokenizer,
    reward_fn,
    n_grpo_steps: int = 200,
    lr: float = 1e-5,
    advantage_eps: float = 1e-6,
    cliprange: float = 0.2,
    rollout_batch_size: int = 256,
    group_size: int = 8,
    sampling_temperature: float = 1.0,
    sampling_min_tokens: int = 4,
    sampling_max_tokens: int = 1024,
    epochs_per_rollout_batch: int = 1,
    train_batch_size: int = 256,
    gradient_accumulation_steps: int = 128,
    loss_type: Literal[
        "no_baseline",
        "reinforce_with_baseline",
        "grpo_clip",
    ] = "reinforce_with_baseline",
    use_std_normalization: bool = True,
    length_normalize: bool = True,
    eval_every: int = 10,
    eval_output_dir: str = "eval_outputs",
    grad_clip: float = 1.0,
    seed: int = 42,
    eval_callback: Callable[[int, dict[str, float]], None] | None = None,
):
    assert train_batch_size % gradient_accumulation_steps == 0, (
        "train_batch_size must be divisible by gradient_accumulation_steps"
    )
    micro_train_batch_size = train_batch_size // gradient_accumulation_steps
    assert rollout_batch_size % group_size == 0, (
        "rollout_batch_size must be divisible by group_size"
    )
    n_prompts_per_rollout_batch = rollout_batch_size // group_size
    assert train_batch_size >= group_size, (
        "train_batch_size must be greater than or equal to group_size"
    )
    n_microbatches_per_rollout_batch = rollout_batch_size // micro_train_batch_size

    device = next(policy.parameters()).device

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=lr,
        weight_decay=0.0,
        betas=(0.9, 0.95),
    )

    prompt_template = load_r1_zero_prompt()

    rollout_sampling_params = SamplingParams(
        temperature=sampling_temperature,
        min_tokens=sampling_min_tokens,
        max_tokens=sampling_max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )
    eval_sampling_params = SamplingParams(
        temperature=sampling_temperature,
        min_tokens=sampling_min_tokens,
        max_tokens=sampling_max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )

    rng = random.Random(seed)
    train_step = 0

    os.makedirs(eval_output_dir, exist_ok=True)

    for i in range(n_grpo_steps):
        # -------------------------------------------------------------------
        # Step 1: sample a batch of questions and generate G rollouts each
        # -------------------------------------------------------------------
        batch_indices = rng.sample(range(len(train_prompts)), n_prompts_per_rollout_batch)
        batch_prompts = [train_prompts[k] for k in batch_indices]
        batch_ground_truths = [train_ground_truths[k] for k in batch_indices]

        repeated_prompts = [q for q in batch_prompts for _ in range(group_size)]
        repeated_ground_truths = [gt for gt in batch_ground_truths for _ in range(group_size)]
        formatted_prompts = [prompt_template.format(question=q) for q in repeated_prompts]

        load_policy_into_vllm_instance(policy, llm)
        raw_responses = llm.generate(formatted_prompts, rollout_sampling_params)
        responses = [r.outputs[0].text for r in raw_responses]

        # -------------------------------------------------------------------
        # Step 2: tokenize and compute old log-probs (once, reused each epoch)
        # -------------------------------------------------------------------
        results = tokenize_prompt_and_output(formatted_prompts, responses, tokenizer)
        input_ids = results["input_ids"].to(device)
        labels = results["labels"].to(device)
        response_mask = results["response_mask"].to(device)

        old_log_probs_list = []
        with torch.no_grad():
            for k in range(n_microbatches_per_rollout_batch):
                s, e = k * micro_train_batch_size, (k + 1) * micro_train_batch_size
                chunk = get_response_log_probs(policy, input_ids[s:e], labels[s:e])
                old_log_probs_list.append(chunk["log_probs"])
        old_log_probs_full = torch.cat(old_log_probs_list, dim=0)

        # -------------------------------------------------------------------
        # Step 3: compute rewards and advantages
        # -------------------------------------------------------------------
        advantages, raw_scores, reward_aggregated = compute_group_normalized_rewards(
            reward_fn,
            responses,
            repeated_ground_truths,
            group_size=group_size,
            advantage_eps=advantage_eps,
            normalize_by_std=use_std_normalization,
        )
        advantages = advantages.to(device)
        raw_scores = raw_scores.to(device)

        # Use pre-computed means — no second/third pass through reward_fn.
        mean_reward = reward_aggregated.get("reward", raw_scores.mean().item())
        mean_format_reward = reward_aggregated.get("format_reward", 0.0)
        mean_answer_reward = reward_aggregated.get("answer_reward", 0.0)

        # -------------------------------------------------------------------
        # Step 4: inner training loop (epochs_per_rollout_batch passes)
        # -------------------------------------------------------------------
        for epoch in range(epochs_per_rollout_batch):
            for j in range(n_microbatches_per_rollout_batch):
                if j % gradient_accumulation_steps == 0:
                    optimizer.zero_grad()

                s, e = j * micro_train_batch_size, (j + 1) * micro_train_batch_size

                log_probs_out = get_response_log_probs(
                    policy,
                    input_ids[s:e],
                    labels[s:e],
                    return_token_entropy=True,
                )

                _, microbatch_meta = grpo_microbatch_train_step(
                    log_probs_out["log_probs"],
                    response_mask[s:e],
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    loss_type=loss_type,
                    raw_rewards=raw_scores[s:e],
                    advantages=advantages[s:e],
                    old_log_probs=old_log_probs_full[s:e],
                    cliprange=cliprange,
                    length_normalize=length_normalize,
                )

                is_last_microbatch = (j + 1) % gradient_accumulation_steps == 0
                if is_last_microbatch:
                    grad_norm = clip_grad_norm_(policy.parameters(), grad_clip).item()
                    optimizer.step()

                    token_entropy = (
                        log_probs_out["token_entropy"] * response_mask[s:e].float()
                    ).sum() / response_mask[s:e].float().sum()

                    # clip fraction (fraction of tokens where ratio was clipped)
                    if loss_type == "grpo_clip":
                        ratio = torch.exp(
                            log_probs_out["log_probs"] - old_log_probs_full[s:e]
                        )
                        clipped = ((ratio < 1 - cliprange) | (ratio > 1 + cliprange))
                        clip_fraction = (clipped & response_mask[s:e]).float().sum() / response_mask[s:e].float().sum()
                    else:
                        clip_fraction = None

                    log_dict = {
                        "train/loss": microbatch_meta["loss"],
                        "train/grad_norm": grad_norm,
                        "train/token_entropy": token_entropy.item(),
                        "train/reward": mean_reward,
                        "train/format_reward": mean_format_reward,
                        "train/answer_reward": mean_answer_reward,
                        "train/advantage_mean": advantages.mean().item(),
                        "train/advantage_std": advantages.std().item(),
                        "train_step": train_step,
                        "grpo_step": i,
                    }
                    if clip_fraction is not None:
                        log_dict["train/clip_fraction"] = clip_fraction.item()

                    wandb.log(log_dict)
                    logger.info(
                        "grpo_step %d | loss %.4f | grad_norm %.4f | reward %.4f",
                        i, microbatch_meta["loss"], grad_norm, mean_reward,
                    )
                    train_step += 1

        # -------------------------------------------------------------------
        # Step 5: periodic validation evaluation (once per rollout)
        # -------------------------------------------------------------------
        if (i + 1) % eval_every == 0:
            output_path = os.path.join(eval_output_dir, f"eval_grpo_step_{i + 1}.jsonl")
            aggregated = evaluate_vllm(
                vllm_model=llm,
                reward_fn=reward_fn,
                prompts=[prompt_template.format(question=q) for q in val_prompts],
                eval_sampling_params=eval_sampling_params,
                ground_truths=val_ground_truths,
                output_path=output_path,
            )
            wandb.log({
                "eval/reward": aggregated.get("reward", 0.0),
                "eval/format_reward": aggregated.get("format_reward", 0.0),
                "eval/answer_reward": aggregated.get("answer_reward", 0.0),
                "grpo_step": i + 1,
            })

            # Notify the caller (e.g. an Optuna trial) of the latest eval
            # metrics.  The callback may raise optuna.TrialPruned() to abort
            # the run early; that exception is intentionally allowed to
            # propagate out of train_model.
            if eval_callback is not None:
                eval_callback(i + 1, aggregated)

    return policy

            



