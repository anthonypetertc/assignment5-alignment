"""
Evaluate Qwen 2.5 Math 1.5B zero-shot performance on GSM8K using the r1_zero prompt.

Running:

```
python scripts/evaluate_gsm8k.py \
    --data-path data/gsm8k/test.jsonl \
    --model-name-or-path Qwen/Qwen2.5-Math-1.5B \
    --output-path outputs/gsm8k_zero_shot.jsonl \
    --num-gpus 1
```
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from statistics import mean
from typing import Callable, List

from tqdm import tqdm
from vllm import LLM, SamplingParams

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

logger = logging.getLogger(__name__)

# Path to the r1_zero prompt template
PROMPTS_DIR = Path(__file__).parent.parent / "cs336_alignment" / "prompts"


def load_r1_zero_prompt() -> str:
    """Load the r1_zero prompt template from disk."""
    prompt_path = PROMPTS_DIR / "r1_zero.prompt"
    return prompt_path.read_text()


def extract_gsm8k_answer(answer_str: str) -> str:
    """Extract the final numeric answer from a GSM8K answer string.

    GSM8K answers end with '#### <answer>', e.g.:
        'She sold 9 * 2 = 18 eggs.\n#### 18'
    """
    if "####" not in answer_str:
        return answer_str.strip()
    return answer_str.split("####")[-1].strip()


def load_gsm8k(data_path: str) -> tuple[list[str], list[str]]:
    """Load GSM8K questions and ground-truth answers from a JSONL file."""
    questions, ground_truths = [], []
    with open(data_path) as f:
        for line in f:
            example = json.loads(line)
            questions.append(example["question"])
            ground_truths.append(extract_gsm8k_answer(example["answer"]))
    return questions, ground_truths


def format_prompts(questions: list[str], prompt_template: str) -> list[str]:
    """Format a list of questions using the r1_zero prompt template."""
    return [prompt_template.format(question=q) for q in questions]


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

    Args:
        vllm_model: Loaded vLLM LLM instance.
        reward_fn: Function(response, ground_truth) -> dict of metric_name -> float.
        prompts: List of formatted prompt strings.
        eval_sampling_params: vLLM SamplingParams for generation.
        ground_truths: Ground-truth answer strings, parallel to prompts.
        output_path: Path to write per-example JSONL results.
        extra_fields: Optional list of dicts with additional fields to include
                      in each output row (e.g., the original question).

    Returns:
        Aggregated mean metrics across all examples.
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

    # Aggregate and log metrics
    aggregated: dict[str, float] = {}
    for key in sorted(all_metrics[0].keys()):
        aggregated[key] = mean(m[key] for m in all_metrics)
        logger.info("%s: %.4f", key, aggregated[key])

    return aggregated


def main(data_path: str, model_name_or_path: str, num_gpus: int, output_path: str):
    # Load data
    logger.info("Loading GSM8K data from %s", data_path)
    questions, ground_truths = load_gsm8k(data_path)
    logger.info("Loaded %d examples", len(questions))

    # Format prompts
    prompt_template = load_r1_zero_prompt()
    prompts = format_prompts(questions, prompt_template)

    # Load model
    logger.info("Loading model: %s", model_name_or_path)
    llm = LLM(
        model=model_name_or_path,
        tensor_parallel_size=num_gpus,
        trust_remote_code=True,
    )

    # Sampling params: stop at </answer> to avoid runaway generation
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=2048,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )

    # Evaluate
    extra_fields = [{"question": q} for q in questions]
    aggregated = evaluate_vllm(
        vllm_model=llm,
        reward_fn=r1_zero_reward_fn,
        prompts=prompts,
        eval_sampling_params=sampling_params,
        ground_truths=ground_truths,
        output_path=output_path,
        extra_fields=extra_fields,
    )

    logger.info("Results written to %s", output_path)
    logger.info("=== Final aggregated metrics ===")
    for key, value in aggregated.items():
        logger.info("  %s: %.4f", key, value)


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(module)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen 2.5 Math 1.5B zero-shot on GSM8K with the r1_zero prompt."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/gsm8k/test.jsonl",
        help="Path to GSM8K JSONL split (default: data/gsm8k/test.jsonl)",
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        default="Qwen/Qwen2.5-Math-1.5B",
        help="HuggingFace model ID or local path (default: Qwen/Qwen2.5-Math-1.5B)",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="Number of GPUs for tensor parallelism (default: 1)",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="outputs/gsm8k_zero_shot.jsonl",
        help="Path to write per-example results JSONL (default: outputs/gsm8k_zero_shot.jsonl)",
    )
    args = parser.parse_args()
    logger.info("running %s", " ".join(sys.argv))
    main(
        data_path=args.data_path,
        model_name_or_path=args.model_name_or_path,
        num_gpus=args.num_gpus,
        output_path=args.output_path,
    )
    logger.info("finished running %s", sys.argv[0])
