"""
Two ablation studies run in a single script, each saved to its own W&B
project and output folder:

  Ablation A — Length normalisation (grpo_length_normalization)
    • masked_mean    (length_normalize=True,  default)
    • masked_normalize (length_normalize=False)

  Ablation B — Standard-deviation normalisation (grpo_group_standard_deviation)
    • use_std_normalization=True   (default)
    • use_std_normalization=False

All other hyperparameters match Section 7.2 of the assignment spec, with
the learning rate set to the tuned value (default 1e-5).

A single vLLM instance is reused across all four conditions to avoid the
~60-second re-init overhead.

Usage:
    python scripts/ablations.py [--lr LR] [--n-grpo-steps N]
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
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

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_PATH    = "Qwen/Qwen2.5-Math-1.5B"
TRAIN_DATA    = str(Path(__file__).parent.parent / "data" / "gsm8k" / "train.jsonl")
VAL_DATA      = str(Path(__file__).parent.parent / "data" / "gsm8k" / "test.jsonl")
POLICY_DEVICE = "cuda:0"
VLLM_DEVICE   = "cuda:1"

# Base hyperparameters shared by every condition (spec Section 7.2).
BASE_HPARAMS: dict[str, Any] = dict(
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
    loss_type="reinforce_with_baseline",
    grad_clip=1.0,
    eval_every=10,
    seed=42,
)


# ---------------------------------------------------------------------------
# Condition descriptor
# ---------------------------------------------------------------------------

@dataclass
class Condition:
    name: str                      # human-readable label
    wandb_project: str             # W&B project for this ablation
    output_subdir: str             # subfolder under the base output dir
    overrides: dict[str, Any] = field(default_factory=dict)  # params that differ


ABLATION_A = [
    Condition(
        name="length_norm_masked_mean",
        wandb_project="cs336-grpo-length-norm",
        output_subdir="length_norm/masked_mean",
        overrides={"length_normalize": True, "use_std_normalization": True},
    ),
    Condition(
        name="length_norm_masked_normalize",
        wandb_project="cs336-grpo-length-norm",
        output_subdir="length_norm/masked_normalize",
        overrides={"length_normalize": False, "use_std_normalization": True},
    ),
]

ABLATION_B = [
    Condition(
        name="std_norm_true",
        wandb_project="cs336-grpo-std-norm",
        output_subdir="std_norm/with_std",
        overrides={"use_std_normalization": True, "length_normalize": True},
    ),
    Condition(
        name="std_norm_false",
        wandb_project="cs336-grpo-std-norm",
        output_subdir="std_norm/no_std",
        overrides={"use_std_normalization": False, "length_normalize": True},
    ),
]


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
# Run one condition
# ---------------------------------------------------------------------------

def run_condition(
    cond: Condition,
    lr: float,
    n_grpo_steps: int,
    llm: LLM,
    tokenizer,
    train_prompts: list[str],
    train_ground_truths: list[str],
    val_prompts: list[str],
    val_ground_truths: list[str],
    base_output_dir: str,
) -> None:
    logger.info("=" * 60)
    logger.info("Condition: %s", cond.name)
    logger.info("  W&B project : %s", cond.wandb_project)
    logger.info("  overrides   : %s", cond.overrides)
    logger.info("=" * 60)

    eval_dir  = os.path.join(base_output_dir, cond.output_subdir, "eval")
    model_dir = os.path.join(base_output_dir, cond.output_subdir, "model")
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    hparams = {**BASE_HPARAMS, **cond.overrides}

    wandb.init(
        project=cond.wandb_project,
        name=f"{cond.name}-lr{lr:.0e}",
        config={"lr": lr, "n_grpo_steps": n_grpo_steps, **hparams},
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
            eval_output_dir=eval_dir,
            **hparams,
        )
        policy.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        logger.info("Saved model → %s", model_dir)
    finally:
        wandb.finish()
        del policy
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run length-norm and std-norm ablations back-to-back"
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--n-grpo-steps", type=int, default=200)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).parent.parent / "outputs" / "ablations"),
    )
    parser.add_argument("--num-val-examples", type=int, default=256,
                        help="Val examples per eval checkpoint (256 ≈ 35 s/eval)")
    parser.add_argument(
        "--ablations", nargs="+", choices=["length_norm", "std_norm"],
        default=["length_norm", "std_norm"],
        help="Which ablation(s) to run",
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

    # ----------------------------------------------------------------
    # Data
    # ----------------------------------------------------------------
    train_examples = load_jsonl(TRAIN_DATA)
    train_prompts = [ex["question"] for ex in train_examples]
    train_ground_truths = [extract_gsm8k_answer(ex["answer"]) for ex in train_examples]
    logger.info("Loaded %d training examples", len(train_prompts))

    val_examples = load_jsonl(VAL_DATA)
    if args.num_val_examples is not None:
        val_examples = val_examples[: args.num_val_examples]
    val_prompts = [ex["question"] for ex in val_examples]
    val_ground_truths = [extract_gsm8k_answer(ex["answer"]) for ex in val_examples]
    logger.info("Using %d validation examples per eval", len(val_prompts))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    # ----------------------------------------------------------------
    # Single vLLM instance reused across all conditions
    # ----------------------------------------------------------------
    logger.info("Initialising vLLM on %s (shared across all conditions)", VLLM_DEVICE)
    llm = init_vllm(MODEL_PATH, device=VLLM_DEVICE, seed=BASE_HPARAMS["seed"])

    # ----------------------------------------------------------------
    # Build condition list
    # ----------------------------------------------------------------
    conditions: list[Condition] = []
    if "length_norm" in args.ablations:
        conditions.extend(ABLATION_A)
    if "std_norm" in args.ablations:
        conditions.extend(ABLATION_B)

    logger.info("Will run %d condition(s): %s", len(conditions),
                [c.name for c in conditions])

    # ----------------------------------------------------------------
    # Run
    # ----------------------------------------------------------------
    for cond in conditions:
        run_condition(
            cond=cond,
            lr=args.lr,
            n_grpo_steps=args.n_grpo_steps,
            llm=llm,
            tokenizer=tokenizer,
            train_prompts=train_prompts,
            train_ground_truths=train_ground_truths,
            val_prompts=val_prompts,
            val_ground_truths=val_ground_truths,
            base_output_dir=args.output_dir,
        )

    logger.info("All conditions complete. Results in %s", args.output_dir)


if __name__ == "__main__":
    main()
