"""Answer extraction and accuracy computation."""

import re


def extract_numeric_answer(text: str) -> str | None:
    """Extract the last number from the model's output."""
    numbers = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if numbers:
        return numbers[-1].replace(",", "")
    return None


def evaluate_results(results: list[dict]) -> dict:
    """Compute accuracy and attach per-question correctness."""
    correct = 0
    for r in results:
        extracted = extract_numeric_answer(r["raw_output"])
        r["extracted_answer"] = extracted
        r["correct"] = extracted is not None and _normalize(extracted) == _normalize(
            r["ground_truth"]
        )
        if r["correct"]:
            correct += 1

    accuracy = correct / len(results) if results else 0.0
    return {"accuracy": accuracy, "correct": correct, "total": len(results)}


def _normalize(value: str) -> str:
    """Normalize a numeric string for comparison."""
    try:
        return str(float(value))
    except ValueError:
        return value.strip().lower()
