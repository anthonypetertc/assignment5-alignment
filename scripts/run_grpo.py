import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Literal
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
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def extract_gsm8k_answer(answer_str: str) -> str:
    if "####" not in answer_str:
        return answer_str.strip()
    return answer_str.split("####")[-1].strip()


def init_vllm(model_id: str, device: str, seed: int, gpu_memory_utilization: float = 0.85) -> LLM:
    """
    Start the vLLM inference process on a separate GPU.
    Monkeypatches from TRL to allow single-GPU vLLM in a non-distributed setting.
    """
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
# Args
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="GRPO training on GSM8K")

    # Data
    parser.add_argument(
        "--train-data-path",
        type=str,
        default="/shared/users/anthonythompson/Repos/assignment5-alignment/data/gsm8k/train.jsonl",
    )
    parser.add_argument(
        "--val-data-path",
        type=str,
        default="/shared/users/anthonythompson/Repos/assignment5-alignment/data/gsm8k/test.jsonl",
    )
    parser.add_argument(
        "--num-train-examples",
        type=int,
        default=None,
        help="Cap on training examples (None = full dataset)",
    )
    parser.add_argument(
        "--num-val-examples",
        type=int,
        default=None,
        help="Cap on val examples. The spec requires >= 1024 for reliable comparison.",
    )

    # Model
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--output-dir", type=str, required=True)

    # GRPO hyperparameters (defaults match Section 7.2 of the assignment spec)
    parser.add_argument("--n-grpo-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--advantage-eps", type=float, default=1e-6)
    parser.add_argument("--cliprange", type=float, default=0.2)
    parser.add_argument("--rollout-batch-size", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--sampling-temperature", type=float, default=1.0)
    parser.add_argument("--sampling-min-tokens", type=int, default=4)
    parser.add_argument("--sampling-max-tokens", type=int, default=1024)
    parser.add_argument("--epochs-per-rollout-batch", type=int, default=1)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument(
        "--loss-type",
        type=str,
        default="reinforce_with_baseline",
        choices=["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    )
    parser.add_argument("--no-std-normalization", action="store_true", default=False)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)

    # Evaluation / logging
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--wandb-project", type=str, default="cs336-grpo")
    parser.add_argument("--wandb-run-name", type=str, default="grpo")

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

    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    wandb.login(key=os.environ["WANDB_API"])
    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
    wandb.define_metric("train_step")
    wandb.define_metric("eval_step")
    wandb.define_metric("train/*", step_metric="train_step")
    wandb.define_metric("eval/*", step_metric="eval_step")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    train_examples = load_jsonl(args.train_data_path)
    if args.num_train_examples is not None:
        train_examples = train_examples[: args.num_train_examples]
    train_prompts = [ex["question"] for ex in train_examples]
    train_ground_truths = [extract_gsm8k_answer(ex["answer"]) for ex in train_examples]
    logger.info("Loaded %d training examples", len(train_prompts))

    val_examples = load_jsonl(args.val_data_path)
    if args.num_val_examples is not None:
        val_examples = val_examples[: args.num_val_examples]
    val_prompts = [ex["question"] for ex in val_examples]
    val_ground_truths = [extract_gsm8k_answer(ex["answer"]) for ex in val_examples]
    logger.info("Loaded %d validation examples", len(val_prompts))

    if len(val_prompts) < 1024:
        logger.warning(
            "Only %d val examples — spec recommends >= 1024 for reliable comparisons.",
            len(val_prompts),
        )

    # ------------------------------------------------------------------
    # Models: policy on cuda:0, vLLM on cuda:1
    # ------------------------------------------------------------------
    policy_device = "cuda:0"
    vllm_device = "cuda:1"

    logger.info("Loading policy from %s onto %s", args.model_path, policy_device)
    policy = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(policy_device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    logger.info("Initialising vLLM on %s", vllm_device)
    llm = init_vllm(
        args.model_path,
        device=vllm_device,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    policy = train_model(
        policy=policy,
        llm=llm,
        train_prompts=train_prompts,
        train_ground_truths=train_ground_truths,
        val_prompts=val_prompts,
        val_ground_truths=val_ground_truths,
        tokenizer=tokenizer,
        reward_fn=r1_zero_reward_fn,
        n_grpo_steps=args.n_grpo_steps,
        lr=args.lr,
        advantage_eps=args.advantage_eps,
        cliprange=args.cliprange,
        rollout_batch_size=args.rollout_batch_size,
        group_size=args.group_size,
        sampling_temperature=args.sampling_temperature,
        sampling_min_tokens=args.sampling_min_tokens,
        sampling_max_tokens=args.sampling_max_tokens,
        epochs_per_rollout_batch=args.epochs_per_rollout_batch,
        train_batch_size=args.train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        loss_type=args.loss_type,
        use_std_normalization=not args.no_std_normalization,
        eval_every=args.eval_every,
        eval_output_dir=os.path.join(args.output_dir, "eval"),
        grad_clip=args.grad_clip,
        seed=args.seed,
    )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    policy.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Model saved to %s", args.output_dir)
    wandb.finish()


if __name__ == "__main__":
    args = parse_args()
    logger.info("running: %s", " ".join(sys.argv))
    main(args)
