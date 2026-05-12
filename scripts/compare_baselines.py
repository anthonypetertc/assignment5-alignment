"""
Compare GRPO loss types: no_baseline vs reinforce_with_baseline.

Runs both conditions sequentially, reusing a single vLLM instance.
Each condition gets its own W&B run so reward curves are easy to overlay.

Usage:
    python scripts/compare_baselines.py [--lr LR] [--n-grpo-steps N]
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import wandb
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM
from vllm.model_executor import set_random_seed as vllm_set_random_seed

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.training_loop import train_model

logger = logging.getLogger(__name__)

MODEL_PATH   = "Qwen/Qwen2.5-Math-1.5B"
TRAIN_DATA   = str(Path(__file__).parent.parent / "data" / "gsm8k" / "train.jsonl")
VAL_DATA     = str(Path(__file__).parent.parent / "data" / "gsm8k" / "test.jsonl")
POLICY_DEVICE = "cuda:0"
VLLM_DEVICE   = "cuda:1"

# All hyperparameters match the spec Section 7.2 defaults; only loss_type varies.
FIXED_HPARAMS = dict(
    advantage_eps=1e-6,
    cliprange=0.2,
    rollout_batch_size=256,
    group_size=8,
    sampling_temperature=1.0,
    sampling_min_tokens=4,
    sampling_max_tokens=512,
    epochs_per_rollout_batch=1,
    train_batch_size=256,
    gradient_accumulation_steps=128,
    use_std_normalization=True,
    grad_clip=1.0,
    eval_every=10,
    seed=42,
)

CONDITIONS = ["no_baseline", "reinforce_with_baseline"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def extract_gsm8k_answer(answer_str: str) -> str:
    if "####" not in answer_str:
        return answer_str.strip()
    return answer_str.split("####")[-1].strip()


def init_vllm(model_id: str, device: str, seed: int,
              gpu_memory_utilization: float = 0.85) -> LLM:
    vllm_set_random_seed(seed)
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


# ---------------------------------------------------------------------------
# Per-condition run
# ---------------------------------------------------------------------------

def run_condition(
    loss_type: str,
    lr: float,
    n_grpo_steps: int,
    llm: LLM,
    tokenizer,
    train_prompts: list[str],
    train_ground_truths: list[str],
    val_prompts: list[str],
    val_ground_truths: list[str],
    output_dir: str,
    wandb_project: str,
) -> None:
    logger.info("=" * 60)
    logger.info("Starting condition: loss_type=%s  lr=%.2e", loss_type, lr)
    logger.info("=" * 60)

    run_name = f"baselines-{loss_type}-lr{lr:.0e}"
    eval_dir = os.path.join(output_dir, loss_type, "eval")
    model_dir = os.path.join(output_dir, loss_type, "model")
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    wandb.init(
        project=wandb_project,
        name=run_name,
        config={"loss_type": loss_type, "lr": lr, "n_grpo_steps": n_grpo_steps,
                **FIXED_HPARAMS},
        reinit="finish_previous",
    )
    wandb.define_metric("train_step")
    wandb.define_metric("eval_step")
    wandb.define_metric("train/*", step_metric="train_step")
    wandb.define_metric("eval/*", step_metric="eval_step")

    policy = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(POLICY_DEVICE)

    try:
        policy = train_model(
            policy=policy,
            llm=llm,
            train_prompts=train_prompts,
            train_ground_truths=train_ground_truths,
            val_prompts=val_prompts,
            val_ground_truths=val_ground_truths,
            tokenizer=tokenizer,
            reward_fn=r1_zero_reward_fn,
            n_grpo_steps=n_grpo_steps,
            lr=lr,
            loss_type=loss_type,
            eval_output_dir=eval_dir,
            **FIXED_HPARAMS,
        )
        policy.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        logger.info("Model saved to %s", model_dir)
    finally:
        wandb.finish()
        del policy
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare no_baseline vs reinforce_with_baseline")
    parser.add_argument("--lr", type=float, default=2*1e-5,
                        help="Learning rate (use your tuned value)")
    parser.add_argument("--n-grpo-steps", type=int, default=70,
                        help="Number of GRPO steps per condition")
    parser.add_argument("--output-dir", type=str,
                        default=str(Path(__file__).parent.parent / "outputs" / "baselines"))
    parser.add_argument("--wandb-project", type=str, default="cs336-grpo-baselines")
    parser.add_argument("--num-val-examples", type=int, default=256,
                        help="Cap val examples for speed (full set = 1319; 256 gives reliable ranking in ~35s/eval)")
    parser.add_argument(
        "--conditions", nargs="+",
        choices=CONDITIONS, default=CONDITIONS,
        help="Which conditions to run (default: both)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(module)s - %(levelname)s - %(message)s",
        level=logging.INFO,
        stream=sys.stdout,
    )
    args = parse_args()
    load_dotenv(Path(__file__).parent.parent / ".env")
    wandb.login(key=os.environ["WANDB_API"])

    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    train_examples = load_jsonl(TRAIN_DATA)
    train_prompts = [ex["question"] for ex in train_examples]
    train_ground_truths = [extract_gsm8k_answer(ex["answer"]) for ex in train_examples]
    logger.info("Loaded %d training examples", len(train_prompts))

    val_examples = load_jsonl(VAL_DATA)
    if args.num_val_examples is not None:
        val_examples = val_examples[: args.num_val_examples]
    val_prompts = [ex["question"] for ex in val_examples]
    val_ground_truths = [extract_gsm8k_answer(ex["answer"]) for ex in val_examples]
    logger.info("Loaded %d validation examples", len(val_prompts))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    # ------------------------------------------------------------------
    # Single vLLM instance reused across both conditions
    # ------------------------------------------------------------------
    logger.info("Initialising vLLM on %s", VLLM_DEVICE)
    llm = init_vllm(MODEL_PATH, device=VLLM_DEVICE, seed=FIXED_HPARAMS["seed"])

    # ------------------------------------------------------------------
    # Run each condition
    # ------------------------------------------------------------------
    for loss_type in args.conditions:
        run_condition(
            loss_type=loss_type,
            lr=args.lr,
            n_grpo_steps=args.n_grpo_steps,
            llm=llm,
            tokenizer=tokenizer,
            train_prompts=train_prompts,
            train_ground_truths=train_ground_truths,
            val_prompts=val_prompts,
            val_ground_truths=val_ground_truths,
            output_dir=args.output_dir,
            wandb_project=args.wandb_project,
        )

    logger.info("All conditions complete. Results in %s", args.output_dir)


if __name__ == "__main__":
    main()
