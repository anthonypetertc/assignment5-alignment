"""
Convert GSM8K train.jsonl into SFT format for Qwen 2.5 Math 1.5B fine-tuning.

Each output row has:
  {
    "prompt":   the r1_zero formatted prompt (ends with "Assistant: <think>"),
    "response": the target continuation  "<cot></think> <answer> N </answer>"
  }

The GSM8K chain-of-thought uses inline calculator annotations like
  "48/2 = <<48/2=24>>24"
which we strip to leave clean arithmetic steps like
  "48/2 = 24"

Running:
    python scripts/build_gsm8k_sft.py \
        --input  data/gsm8k/train.jsonl \
        --output data/gsm8k/sft.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent.parent / "cs336_alignment" / "prompts"


def load_r1_zero_prompt() -> str:
    return (PROMPTS_DIR / "r1_zero.prompt").read_text()


def clean_cot(raw_cot: str) -> str:
    """Remove GSM8K's <<expression=result>> calculator annotations.

    Example:
        "48/2 = <<48/2=24>>24"  →  "48/2 = 24"
    """
    return re.sub(r"<<[^>]*>>", "", raw_cot).strip()


def parse_gsm8k_answer(answer_str: str) -> tuple[str, str]:
    """Split a GSM8K answer string into (chain_of_thought, final_answer).

    The final answer follows the '####' delimiter on the last line.
    """
    parts = answer_str.split("####")
    cot = parts[0].strip()
    final = parts[-1].strip()
    return cot, final


def convert(input_path: str, output_path: str) -> None:
    prompt_template = load_r1_zero_prompt()

    # The template ends with "Assistant: <think>" — the response is everything
    # the model should generate after that token, i.e. the CoT content followed
    # by the closing tag and the answer tags.
    examples = []
    skipped = 0

    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            question = ex["question"]
            raw_answer = ex["answer"]

            if "####" not in raw_answer:
                skipped += 1
                continue

            raw_cot, final_answer = parse_gsm8k_answer(raw_answer)
            clean = clean_cot(raw_cot)

            prompt = prompt_template.format(question=question)

            # The prompt already contains "Assistant: <think>", so the response
            # begins inside the think block and closes it before the answer tag.
            response = f"{clean}</think> <answer> {final_answer} </answer>"

            examples.append({"prompt": prompt, "response": response})

    with open(output_path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Wrote {len(examples)} examples to {output_path}")
    if skipped:
        print(f"Skipped {skipped} examples missing '####' delimiter")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert GSM8K train split to r1_zero SFT format."
    )
    parser.add_argument(
        "--input",
        default="data/gsm8k/train.jsonl",
        help="Path to GSM8K train.jsonl (default: data/gsm8k/train.jsonl)",
    )
    parser.add_argument(
        "--output",
        default="data/gsm8k/sft.jsonl",
        help="Path to write SFT JSONL (default: data/gsm8k/sft.jsonl)",
    )
    args = parser.parse_args()
    print("running %s", " ".join(sys.argv))
    convert(args.input, args.output)
