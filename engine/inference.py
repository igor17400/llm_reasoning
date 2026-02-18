"""Ollama inference with two-stage prompting for Zero-shot-CoT."""

import ollama


def query_model(
    question: str,
    model_name: str,
    strategy: str,
    reasoning_trigger: str | None,
    answer_trigger: str,
) -> dict:
    """Run inference on a single question, returning the model's output.

    For zero_shot: single-stage prompting.
    For zero_shot_cot: two-stage prompting (reasoning then answer extraction).
    """
    if strategy == "zero_shot":
        return _zero_shot(question, model_name, answer_trigger)
    elif strategy == "zero_shot_cot":
        return _zero_shot_cot(question, model_name, reasoning_trigger, answer_trigger)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def _zero_shot(question: str, model_name: str, answer_trigger: str) -> dict:
    """Standard zero-shot: single prompt, extract answer directly."""
    prompt = f"Q: {question}\nA: {answer_trigger}"
    response = _generate(model_name, prompt)
    return {
        "prompt": prompt,
        "reasoning": None,
        "raw_output": response,
    }


def _zero_shot_cot(
    question: str,
    model_name: str,
    reasoning_trigger: str,
    answer_trigger: str,
) -> dict:
    """Zero-shot-CoT: two-stage prompting."""
    # Stage 1: Elicit reasoning
    stage1_prompt = f"Q: {question}\nA: {reasoning_trigger}"
    reasoning = _generate(model_name, stage1_prompt)

    # Stage 2: Extract final answer
    stage2_prompt = (
        f"Q: {question}\nA: {reasoning_trigger} {reasoning} {answer_trigger}"
    )
    answer_output = _generate(model_name, stage2_prompt)

    return {
        "prompt": stage2_prompt,
        "reasoning": reasoning,
        "raw_output": answer_output,
    }


def _generate(model_name: str, prompt: str) -> str:
    """Call Ollama generate with deterministic settings."""
    response = ollama.generate(
        model=model_name,
        prompt=prompt,
        options={"temperature": 0, "num_predict": 512},
    )
    return response["response"]
