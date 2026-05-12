"""
Off-policy GRPO hyperparameter sweep: epochs_per_rollout_batch × train_batch_size.

Key design decisions
--------------------
* rollout_batch_size is FIXED at 256 (per the assignment).
* loss_type is FIXED to "grpo_clip" (required for off-policy training).
* micro_train_batch_size is FIXED at 2 (= 256 // 128, the on-policy baseline).
  gradient_accumulation_steps is derived as train_batch_size // 2 so that
  peak GPU memory stays constant as train_batch_size grows.
* Optuna TPESampler + MedianPruner; intermediate eval rewards are reported
  so the pruner can kill unpromising trials early.
* A single vLLM instance is reused across all trials (weights are reloaded
  from the pretrained checkpoint at the start of each trial).

Sweep space
-----------
epochs_per_rollout_batch : categorical {1, 2, 4, 8}
    1  → on-policy baseline
    >1 → off-policy; more gradient steps before the next rollout
train_batch_size : categorical {32, 64, 128, 256}
    Controls how many rollout samples form one effective batch (= one optimizer
    step).  Smaller values → more optimizer steps per rollout epoch.
    All values divide rollout_batch_size=256 evenly, so no remainder microbatches.

Why these ranges?
    - epochs_per_rollout_batch: 1 is the on-policy baseline; 8 is already very
      off-policy (8× reuse of stale samples).  Powers of two give logarithmic
      coverage.
    - train_batch_size: 256 (=rollout_batch_size) gives one optimizer step per
      epoch (on-policy-like); 32 gives 8 steps per epoch, densely updating the
      policy within each rollout.  Powers of two again give log coverage.

Usage
-----
    python scripts/sweep_off_policy_grpo.py [--n-trials N] [--output-dir DIR]
    python scripts/sweep_off_policy_grpo.py --n-trials 16 --storage sqlite:///off_policy_sweep.db
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from unittest.mock import patch

import optuna
import torch
import wandb
from dotenv import load_dotenv
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM
from vllm.model_executor import set_random_seed as vllm_set_random_seed

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.training_loop import train_model

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_PATH = "Qwen/Qwen2.5-Math-1.5B"
TRAIN_DATA_PATH = str(
    Path(__file__).parent.parent / "data" / "gsm8k" / "train.jsonl"
)
VAL_DATA_PATH = str(
    Path(__file__).parent.parent / "data" / "gsm8k" / "test.jsonl"
)

N_GRPO_STEPS = 50        # per the assignment request
EVAL_EVERY = 10          # how often to report to the pruner
N_TRIALS = 16            # total Optuna trials (override with --n-trials)

POLICY_DEVICE = "cuda:0"
VLLM_DEVICE = "cuda:1"
SEED = 42

# The micro-batch size is fixed at 2 (= baseline 256 // 128).
# gradient_accumulation_steps = train_batch_size // MICRO_BATCH_SIZE.
MICRO_BATCH_SIZE = 2

# Hyperparameters that never change across the sweep.
FIXED_HPARAMS = dict(
    rollout_batch_size=256,
    group_size=8,
    loss_type="grpo_clip",
    lr=1e-5,
    advantage_eps=1e-6,
    cliprange=0.2,
    sampling_temperature=1.0,
    sampling_min_tokens=4,
    sampling_max_tokens=512,
    use_std_normalization=True,
    length_normalize=True,
    grad_clip=1.0,
)

# Search space
EPOCHS_CHOICES = [1, 2, 4, 8]
TRAIN_BATCH_CHOICES = [32, 64, 128, 256]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def extract_gsm8k_answer(answer_str: str) -> str:
    if "####" not in answer_str:
        return answer_str.strip()
    return answer_str.split("####")[-1].strip()


# ---------------------------------------------------------------------------
# vLLM initialisation (called once)
# ---------------------------------------------------------------------------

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
# Optuna objective
# ---------------------------------------------------------------------------

def make_objective(
    llm: LLM,
    tokenizer,
    train_prompts: list[str],
    train_ground_truths: list[str],
    val_prompts: list[str],
    val_ground_truths: list[str],
    output_dir: str,
    wandb_project: str,
):
    def objective(trial: optuna.Trial) -> float:
        epochs = trial.suggest_categorical("epochs_per_rollout_batch", EPOCHS_CHOICES)
        train_bs = trial.suggest_categorical("train_batch_size", TRAIN_BATCH_CHOICES)

        # Derived: keep micro-batch size constant so GPU memory doesn't change.
        grad_accum = train_bs // MICRO_BATCH_SIZE

        logger.info(
            "Trial %d | epochs_per_rollout_batch=%d | train_batch_size=%d "
            "| gradient_accumulation_steps=%d",
            trial.number, epochs, train_bs, grad_accum,
        )

        # --------------------------------------------------------------------
        # Fresh policy from pretrained weights
        # --------------------------------------------------------------------
        policy = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).to(POLICY_DEVICE)

        # --------------------------------------------------------------------
        # Per-trial W&B run
        # --------------------------------------------------------------------
        run_name = (
            f"offpolicy-e{epochs}-tbs{train_bs}-trial{trial.number}"
        )
        trial_config = {
            "epochs_per_rollout_batch": epochs,
            "train_batch_size": train_bs,
            "gradient_accumulation_steps": grad_accum,
            "trial": trial.number,
            **FIXED_HPARAMS,
        }
        wandb.init(
            project=wandb_project,
            name=run_name,
            config=trial_config,
            reinit=True,
        )
        wandb.define_metric("grpo_step")
        wandb.define_metric("train/*", step_metric="grpo_step")
        wandb.define_metric("eval/*", step_metric="grpo_step")

        trial_eval_dir = os.path.join(output_dir, f"trial_{trial.number}", "eval")
        os.makedirs(trial_eval_dir, exist_ok=True)

        last_answer_reward: list[float] = []

        def eval_callback(grpo_step: int, metrics: dict[str, float]) -> None:
            answer_reward = metrics.get("answer_reward", metrics.get("reward", 0.0))
            last_answer_reward.append(answer_reward)
            trial.report(answer_reward, grpo_step)
            logger.info(
                "  Trial %d | grpo_step %d | eval answer_reward %.4f",
                trial.number, grpo_step, answer_reward,
            )
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            train_model(
                policy=policy,
                llm=llm,
                train_prompts=train_prompts,
                train_ground_truths=train_ground_truths,
                val_prompts=val_prompts,
                val_ground_truths=val_ground_truths,
                tokenizer=tokenizer,
                reward_fn=r1_zero_reward_fn,
                n_grpo_steps=N_GRPO_STEPS,
                eval_every=EVAL_EVERY,
                eval_output_dir=trial_eval_dir,
                seed=SEED,
                eval_callback=eval_callback,
                epochs_per_rollout_batch=epochs,
                train_batch_size=train_bs,
                gradient_accumulation_steps=grad_accum,
                **FIXED_HPARAMS,
            )
        except optuna.TrialPruned:
            wandb.finish(quiet=True)
            del policy
            torch.cuda.empty_cache()
            raise
        finally:
            wandb.finish(quiet=True)
            del policy
            torch.cuda.empty_cache()

        return last_answer_reward[-1] if last_answer_reward else 0.0

    return objective


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Off-policy GRPO sweep: epochs_per_rollout_batch × train_batch_size"
    )
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).parent.parent / "outputs" / "off_policy_sweep"),
    )
    parser.add_argument("--wandb-project", type=str, default="cs336-grpo-off-policy-sweep")
    parser.add_argument(
        "--num-val-examples",
        type=int,
        default=256,
        help="Cap val set size (256 is enough to rank configs; use 1319 for the final run)",
    )
    parser.add_argument(
        "--storage",
        type=str,
        default=None,
        help="Optuna storage URL (e.g. sqlite:///off_policy_sweep.db) for resumable studies",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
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
    # Load data
    # ------------------------------------------------------------------
    train_examples = load_jsonl(TRAIN_DATA_PATH)
    train_prompts = [ex["question"] for ex in train_examples]
    train_ground_truths = [extract_gsm8k_answer(ex["answer"]) for ex in train_examples]
    logger.info("Loaded %d training examples", len(train_prompts))

    val_examples = load_jsonl(VAL_DATA_PATH)
    if args.num_val_examples is not None:
        val_examples = val_examples[: args.num_val_examples]
    val_prompts = [ex["question"] for ex in val_examples]
    val_ground_truths = [extract_gsm8k_answer(ex["answer"]) for ex in val_examples]
    logger.info("Loaded %d validation examples", len(val_prompts))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    # ------------------------------------------------------------------
    # vLLM — one instance shared across all trials
    # ------------------------------------------------------------------
    logger.info("Initialising vLLM on %s (shared across all trials)", VLLM_DEVICE)
    llm = init_vllm(
        MODEL_PATH,
        device=VLLM_DEVICE,
        seed=SEED,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    # ------------------------------------------------------------------
    # Optuna study
    # ------------------------------------------------------------------
    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=SEED),
        pruner=MedianPruner(
            n_startup_trials=3,   # run 3 full trials before pruning
            n_warmup_steps=20,    # don't prune within the first 20 GRPO steps
        ),
        study_name="grpo_off_policy_sweep",
        storage=args.storage,
        load_if_exists=True,
    )

    objective = make_objective(
        llm=llm,
        tokenizer=tokenizer,
        train_prompts=train_prompts,
        train_ground_truths=train_ground_truths,
        val_prompts=val_prompts,
        val_ground_truths=val_ground_truths,
        output_dir=args.output_dir,
        wandb_project=args.wandb_project,
    )

    study.optimize(objective, n_trials=args.n_trials)

    # ------------------------------------------------------------------
    # Report results
    # ------------------------------------------------------------------
    best = study.best_trial
    print("\n=== Best trial ===")
    print(f"  Eval answer_reward @ {N_GRPO_STEPS} steps : {best.value:.4f}")
    print(f"  epochs_per_rollout_batch                  : {best.params['epochs_per_rollout_batch']}")
    print(f"  train_batch_size                          : {best.params['train_batch_size']}")
    print(f"  gradient_accumulation_steps (derived)     : {best.params['train_batch_size'] // MICRO_BATCH_SIZE}")

    all_results = {
        "best_value": best.value,
        "best_params": best.params,
        "n_grpo_steps": N_GRPO_STEPS,
        "eval_every": EVAL_EVERY,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "all_trials": [
            {
                "number": t.number,
                "value": t.value,
                "params": t.params,
                "state": str(t.state),
                "intermediate_values": t.intermediate_values,
            }
            for t in study.trials
        ],
    }

    results_path = Path(args.output_dir) / "off_policy_sweep_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Results saved to %s", results_path)

    print("\n=== All completed trials (sorted by value) ===")
    completed = [t for t in study.trials if t.value is not None]
    for t in sorted(completed, key=lambda t: t.value, reverse=True):
        grad_accum = t.params["train_batch_size"] // MICRO_BATCH_SIZE
        print(
            f"  Trial {t.number:2d} | "
            f"epochs={t.params['epochs_per_rollout_batch']} | "
            f"tbs={t.params['train_batch_size']} | "
            f"grad_accum={grad_accum} | "
            f"answer_reward={t.value:.4f} | "
            f"state={t.state}"
        )


if __name__ == "__main__":
    main()
