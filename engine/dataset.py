"""GSM8K dataset loading and sampling."""

import re

from datasets import load_dataset


def load_gsm8k(split: str, sample_pct: float, seed: int) -> list[dict]:
    """Load GSM8K and return a sampled list of {question, answer} dicts."""
    ds = load_dataset("gsm8k", "main", split=split)
    n_samples = max(1, int(len(ds) * sample_pct))
    ds = ds.shuffle(seed=seed).select(range(n_samples))

    examples = []
    for row in ds:
        question = row["question"]
        ground_truth = _extract_ground_truth(row["answer"])
        examples.append({"question": question, "ground_truth": ground_truth})

    return examples


def _extract_ground_truth(answer_text: str) -> str:
    """Extract the numeric answer after #### in GSM8K format."""
    match = re.search(r"####\s*(.+)", answer_text)
    if match:
        return match.group(1).strip().replace(",", "")
    return answer_text.strip()
