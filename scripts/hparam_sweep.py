"""
Hyperparameter sweep over learning rate and effective batch size using Optuna.

Trains on 1024 examples for a short number of steps per trial, using:
  - TPE sampler (Bayesian optimisation)
  - Median pruner (kills poor trials early)
  - Exponentially-smoothed training loss as the objective

Usage:
    python scripts/hparam_sweep.py
"""

import itertools
import json
import logging
import os
import random
import sys
from pathlib import Path

import optuna
import torch
from dotenv import load_dotenv
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs336_alignment.sft_helpers import (
    get_response_log_probs,
    sft_microbatch_train_step,
    tokenize_prompt_and_output,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — tune these to control sweep speed
# ---------------------------------------------------------------------------
MODEL_PATH = "Qwen/Qwen2.5-Math-1.5B"
SFT_DATA_PATH = str(
    Path(__file__).parent.parent / "data" / "gsm8k" / "sft.jsonl"
)
N_EXAMPLES = 1024
N_TRAIN_STEPS = 100       # short per-trial budget for speed
REPORT_EVERY = 20         # report loss to pruner every N steps
N_TRIALS = 15             # total Optuna trials
EMA_ALPHA = 0.1           # smoothing for loss reporting
DEVICE = "cuda:0"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def objective(trial: optuna.Trial, examples: list[dict], tokenizer) -> float:
    # --- suggest hyperparameters ---
    lr = trial.suggest_float("lr", 1e-6, 1e-4, log=True)
    micro_batch_size = trial.suggest_categorical("micro_batch_size", [1, 2, 4])
    grad_accum_steps = trial.suggest_categorical("grad_accum_steps", [8, 16, 32])

    logger.info(
        "Trial %d | lr=%.2e  micro_bs=%d  grad_accum=%d  (eff_bs=%d)",
        trial.number, lr, micro_batch_size, grad_accum_steps,
        micro_batch_size * grad_accum_steps,
    )

    # --- model ---
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).to(DEVICE)
    model.train()

    data_loader = DataLoader(examples, batch_size=micro_batch_size, shuffle=True)
    data_iterator = itertools.cycle(data_loader)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    smoothed_loss = None

    try:
        for step in range(N_TRAIN_STEPS):
            optimizer.zero_grad()
            step_loss = 0.0

            for _ in range(grad_accum_steps):
                batch = next(data_iterator)
                tokenized = tokenize_prompt_and_output(
                    batch["prompt"], batch["response"], tokenizer
                )
                log_probs_dict = get_response_log_probs(
                    model,
                    tokenized["input_ids"].to(DEVICE),
                    tokenized["labels"].to(DEVICE),
                )
                _, metadata = sft_microbatch_train_step(
                    log_probs_dict["log_probs"],
                    tokenized["response_mask"].to(DEVICE),
                    grad_accum_steps,
                )
                step_loss += metadata["loss"]

            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            avg_loss = step_loss / grad_accum_steps
            smoothed_loss = (
                avg_loss if smoothed_loss is None
                else (1 - EMA_ALPHA) * smoothed_loss + EMA_ALPHA * avg_loss
            )

            if (step + 1) % REPORT_EVERY == 0:
                trial.report(smoothed_loss, step)
                logger.info("  step %d | smoothed_loss %.4f", step + 1, smoothed_loss)
                if trial.should_prune():
                    raise optuna.TrialPruned()

    finally:
        del model
        torch.cuda.empty_cache()

    return smoothed_loss


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(message)s",
        level=logging.INFO,
        stream=sys.stdout,
    )
    load_dotenv(Path(__file__).parent.parent / ".env")

    # Fixed dataset
    examples = load_jsonl(SFT_DATA_PATH)
    random.seed(42)
    random.shuffle(examples)
    examples = examples[:N_EXAMPLES]
    logger.info("Loaded %d training examples", len(examples))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    study = optuna.create_study(
        direction="minimize",
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=40),
        study_name="sft_hparam_sweep",
    )

    study.optimize(
        lambda trial: objective(trial, examples, tokenizer),
        n_trials=N_TRIALS,
    )

    # --- report results ---
    best = study.best_trial
    print("\n=== Best trial ===")
    print(f"  Smoothed loss : {best.value:.4f}")
    print(f"  Params        :")
    for k, v in best.params.items():
        print(f"    {k} = {v}")
    print(
        f"  Effective batch size: "
        f"{best.params['micro_batch_size'] * best.params['grad_accum_steps']}"
    )

    # Save all results
    out_path = Path(__file__).parent.parent / "outputs" / "hparam_sweep.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "best_value": best.value,
                "best_params": best.params,
                "all_trials": [
                    {
                        "number": t.number,
                        "value": t.value,
                        "params": t.params,
                        "state": str(t.state),
                    }
                    for t in study.trials
                ],
            },
            f,
            indent=2,
        )
    logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
