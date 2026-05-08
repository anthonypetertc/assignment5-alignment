import argparse
import itertools
import json
import logging
import os
import random
import sys
from pathlib import Path
from statistics import mean
from typing import Callable
from unittest.mock import patch

import torch
import wandb
from dotenv import load_dotenv
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
from vllm import LLM, SamplingParams
from vllm.model_executor import set_random_seed as vllm_set_random_seed

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.sft_helpers import (
    get_response_log_probs,
    sft_microbatch_train_step,
    tokenize_prompt_and_output,
)

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent.parent / "cs336_alignment" / "prompts"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_r1_zero_prompt() -> str:
    return (PROMPTS_DIR / "r1_zero.prompt").read_text()


def extract_gsm8k_answer(answer_str: str) -> str:
    if "####" not in answer_str:
        return answer_str.strip()
    return answer_str.split("####")[-1].strip()


def init_vllm(model_id: str, device: str, seed: int, gpu_memory_utilization: float = 0.85):
    """
    Start the inference process, here we use vLLM to hold a model on
    a GPU separate from the policy.
    """
    vllm_set_random_seed(seed)
    # Monkeypatch from TRL:
    # https://github.com/huggingface/trl/blob/
    # 22759c820867c8659d00082ba8cf004e963873c1/trl/trainer/grpo_trainer.py
    # Patch vLLM to make sure we can
    # (1) place the vLLM model on the desired device (world_size_patch) and
    # (2) avoid a test that is not designed for our setting (profiling_patch).
    world_size_patch = patch("torch.distributed.get_world_size", return_value=1)
    profiling_patch = patch(
        "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling",
        return_value=None,
    )
    with world_size_patch, profiling_patch:
        return LLM(
            model=model_id,
            device=device,
            dtype=torch.bfloat16,
            enable_prefix_caching=True,
            gpu_memory_utilization=gpu_memory_utilization,
        )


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


# ---------------------------------------------------------------------------
# Wandb logging helpers
# ---------------------------------------------------------------------------

def log_param_and_grad_stats(model: torch.nn.Module, step: int, log_histograms: bool = False):
    """Log parameter and gradient norms (and optionally histograms) to wandb."""
    total_param_norm_sq = 0.0
    total_grad_norm_sq = 0.0
    log_dict = {}

    for name, param in model.named_parameters():
        param_norm_sq = param.data.float().norm(2).item() ** 2
        total_param_norm_sq += param_norm_sq

        if log_histograms:
            log_dict[f"params/{name}"] = wandb.Histogram(param.data.cpu().float().numpy())

        if param.grad is not None:
            grad_norm_sq = param.grad.float().norm(2).item() ** 2
            total_grad_norm_sq += grad_norm_sq
            if log_histograms:
                log_dict[f"grads/{name}"] = wandb.Histogram(param.grad.cpu().float().numpy())

    log_dict["train/param_norm_sq"] = total_param_norm_sq
    log_dict["train/grad_norm_sq"] = total_grad_norm_sq
    log_dict["train_step"] = step
    wandb.log(log_dict)


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sft-data-path",
        type=str,
        default="/shared/users/anthonythompson/Repos/assignment5-alignment/data/gsm8k/sft.jsonl",
    )
    parser.add_argument(
        "--val-data-path",
        type=str,
        default="/shared/users/anthonythompson/Repos/assignment5-alignment/data/gsm8k/test.jsonl",
    )
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--num-examples", type=int, default=None)  # None = full dataset
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--num-train-steps", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--wandb-run-name", type=str, default="sft")
    parser.add_argument("--wandb-project", type=str, default="cs336-sft")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    logging.basicConfig(
        format="%(asctime)s - %(module)s - %(levelname)s - %(message)s",
        level=logging.INFO,
        stream=sys.stdout,
    )

    # Load wandb API key from .env and initialize
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    wandb.login(key=os.environ["WANDB_API"])
    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))

    # Setup wandb x-axes
    wandb.define_metric("train_step")
    wandb.define_metric("eval_step")
    wandb.define_metric("train/*", step_metric="train_step")
    wandb.define_metric("eval/*", step_metric="eval_step")

    device = "cuda:0"

    # ------------------------------------------------------------------
    # Training data
    # ------------------------------------------------------------------
    examples = load_jsonl(args.sft_data_path)
    random.seed(42)
    random.shuffle(examples)
    if args.num_examples:
        examples = examples[:args.num_examples]

    data_loader = DataLoader(examples, batch_size=args.micro_batch_size, shuffle=True)
    data_iterator = itertools.cycle(data_loader)

    # ------------------------------------------------------------------
    # Validation data  (/data/gsm8k/test.jsonl or MATH/validation.jsonl)
    # ------------------------------------------------------------------
    prompt_template = load_r1_zero_prompt()
    val_examples = load_jsonl(args.val_data_path)
    eval_prompts = [prompt_template.format(question=ex["question"]) for ex in val_examples]
    ground_truths = [extract_gsm8k_answer(ex["answer"]) for ex in val_examples]
    extra_fields = [{"question": ex["question"]} for ex in val_examples]

    eval_sampling_params = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        max_tokens=1024,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    llm = init_vllm(args.model_path, device="cuda:1", seed=42)

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    eval_step = 0

    for step in range(args.num_train_steps):
        model.train()
        optimizer.zero_grad()
        step_loss = 0.0

        for _ in range(args.grad_accum_steps):
            batch = next(data_iterator)
            prompts = batch["prompt"]
            responses = batch["response"]
            tokenized = tokenize_prompt_and_output(prompts, responses, tokenizer)
            log_probs_dict = get_response_log_probs(
                model,
                tokenized["input_ids"].to(device),
                tokenized["labels"].to(device),
            )
            _, metadata = sft_microbatch_train_step(
                log_probs_dict["log_probs"],
                tokenized["response_mask"].to(device),
                args.grad_accum_steps,
            )
            step_loss += metadata["loss"]

        clip_grad_norm_(model.parameters(), 1.0)

        # Log gradients/norms before optimizer step (grads are zeroed after)
        log_histograms = (step + 1) % args.eval_every == 0
        log_param_and_grad_stats(model, step, log_histograms=log_histograms)

        optimizer.step()

        # Log training loss
        wandb.log({"train/loss": step_loss / args.grad_accum_steps, "train_step": step})
        logger.info("step %d | loss %.4f", step, step_loss / args.grad_accum_steps)

        # ------------------------------------------------------------------
        # Periodic evaluation
        # ------------------------------------------------------------------
        if (step + 1) % args.eval_every == 0:
            load_policy_into_vllm_instance(model, llm)
            output_path = os.path.join(args.output_dir, f"eval_step_{eval_step}.jsonl")
            aggregated = evaluate_vllm(
                vllm_model=llm,
                reward_fn=r1_zero_reward_fn,
                prompts=eval_prompts,
                eval_sampling_params=eval_sampling_params,
                ground_truths=ground_truths,
                output_path=output_path,
                extra_fields=extra_fields,
            )
            wandb.log({
                "eval/answer_reward": aggregated.get("answer_reward", 0.0),
                "eval/format_reward": aggregated.get("format_reward", 0.0),
                "eval/reward": aggregated.get("reward", 0.0),
                "eval_step": eval_step,
            })
            eval_step += 1

    # Save final model
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Model saved to %s", args.output_dir)
    wandb.finish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    logger.info("running %s", " ".join(sys.argv))
    main(args)
