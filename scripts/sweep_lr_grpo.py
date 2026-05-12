"""
Learning-rate sweep for GRPO using Optuna TPESampler + MedianPruner.

The objective is the validation *answer_reward* measured at exactly
``N_GRPO_STEPS`` GRPO steps (default 100).  Intermediate eval rewards
(logged every ``EVAL_EVERY`` steps) are reported to Optuna's MedianPruner,
which kills unpromising trials early.

A single vLLM instance is reused across trials (on cuda:1).  The policy
model is reloaded from the pretrained checkpoint at the start of every trial
so each trial starts from identical weights.

Usage:
    python scripts/sweep_lr_grpo.py [--n-trials N] [--output-dir DIR]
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
# Sweep constants — adjust to taste / GPU budget
# ---------------------------------------------------------------------------
MODEL_PATH = "Qwen/Qwen2.5-Math-1.5B"
TRAIN_DATA_PATH = str(
    Path(__file__).parent.parent / "data" / "gsm8k" / "train.jsonl"
)
VAL_DATA_PATH = str(
    Path(__file__).parent.parent / "data" / "gsm8k" / "test.jsonl"
)
N_GRPO_STEPS = 100          # each trial trains for exactly this many steps
EVAL_EVERY = 10             # report to pruner every N GRPO steps
N_TRIALS = 10               # total Optuna trials
LR_LOW = 1e-6               # log-uniform search range
LR_HIGH = 1e-4
POLICY_DEVICE = "cuda:0"
VLLM_DEVICE = "cuda:1"
SEED = 42

# Suggested base hyperparameters (Section 7.2 of the assignment spec).
# sampling_max_tokens is reduced from 1024 → 512 for the sweep to prevent
# vLLM KV-cache exhaustion: when many of the 256 simultaneous sequences all
# grow toward 1024 tokens vLLM preempts and recomputes them, turning a 7-second
# rollout into a 7-25 minute one.  512 tokens is still long enough for the model
# to produce a correct answer at this stage of training.
BASE_HPARAMS = dict(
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
    use_std_normalization=True,
    grad_clip=1.0,
)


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
# vLLM initialisation (called once before the study)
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
        lr = trial.suggest_float("lr", LR_LOW, LR_HIGH, log=True)
        logger.info("Trial %d | lr=%.3e", trial.number, lr)

        # ----------------------------------------------------------------
        # Fresh policy from pretrained weights for each trial
        # ----------------------------------------------------------------
        policy = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).to(POLICY_DEVICE)

        # ----------------------------------------------------------------
        # Per-trial W&B run — keeps reward curves for each LR separate
        # ----------------------------------------------------------------
        run = wandb.init(
            project=wandb_project,
            name=f"lr-sweep-trial-{trial.number}-lr{lr:.2e}",
            config={"lr": lr, "trial": trial.number, **BASE_HPARAMS},
            reinit=True,
        )
        wandb.define_metric("train_step")
        wandb.define_metric("eval_step")
        wandb.define_metric("train/*", step_metric="train_step")
        wandb.define_metric("eval/*", step_metric="eval_step")

        trial_eval_dir = os.path.join(output_dir, f"trial_{trial.number}", "eval")
        os.makedirs(trial_eval_dir, exist_ok=True)

        # Accumulate eval answer rewards so we can return the final one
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
                lr=lr,
                eval_every=EVAL_EVERY,
                eval_output_dir=trial_eval_dir,
                seed=SEED,
                eval_callback=eval_callback,
                **BASE_HPARAMS,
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
    parser = argparse.ArgumentParser(description="GRPO LR sweep via Optuna")
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).parent.parent / "outputs" / "lr_sweep"),
    )
    parser.add_argument("--wandb-project", type=str, default="cs336-grpo-lr-sweep")
    parser.add_argument(
        "--num-val-examples",
        type=int,
        default=256,
        help="Cap val set size for the sweep (full set = 1319; 256 is enough to rank LRs)",
    )
    parser.add_argument(
        "--storage",
        type=str,
        default=None,
        help="Optuna storage URL (e.g. sqlite:///sweep.db) for resumable studies",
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
    # Load data
    # ----------------------------------------------------------------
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

    # ----------------------------------------------------------------
    # Initialise vLLM once; reused across all trials
    # ----------------------------------------------------------------
    logger.info("Initialising vLLM on %s (reused across all trials)", VLLM_DEVICE)
    llm = init_vllm(MODEL_PATH, device=VLLM_DEVICE, seed=SEED)

    # ----------------------------------------------------------------
    # Optuna study
    # ----------------------------------------------------------------
    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=SEED),
        pruner=MedianPruner(
            n_startup_trials=3,   # don't prune until 3 complete trials exist
            n_warmup_steps=20,    # don't prune before step 20 within a trial
        ),
        study_name="grpo_lr_sweep",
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

    # ----------------------------------------------------------------
    # Report results
    # ----------------------------------------------------------------
    best = study.best_trial
    print("\n=== Best trial ===")
    print(f"  Eval answer_reward @ {N_GRPO_STEPS} steps : {best.value:.4f}")
    print(f"  lr                                       : {best.params['lr']:.3e}")

    all_results = {
        "best_value": best.value,
        "best_params": best.params,
        "n_grpo_steps": N_GRPO_STEPS,
        "eval_every": EVAL_EVERY,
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

    results_path = Path(args.output_dir) / "lr_sweep_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Results saved to %s", results_path)

    print("\n=== All completed trials (sorted by value) ===")
    completed = [
        t for t in study.trials
        if t.value is not None
    ]
    for t in sorted(completed, key=lambda t: t.value, reverse=True):
        print(f"  Trial {t.number:2d} | lr={t.params['lr']:.3e} | "
              f"answer_reward={t.value:.4f} | state={t.state}")


if __name__ == "__main__":
    main()
