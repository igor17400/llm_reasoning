"""Main Hydra entry point for running experiments."""

import json
import logging
import os
import sys

import hydra
from omegaconf import DictConfig
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

# Add project root to path so engine modules are importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine.dataset import load_gsm8k
from engine.evaluate import evaluate_results
from engine.inference import query_model

log = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("datasets").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> float:
    log.info(
        f"Running: model={cfg.model.label}, prompt={cfg.prompt.strategy}, "
        f"sample_pct={cfg.dataset.sample_pct}"
    )

    # Load dataset
    examples = load_gsm8k(
        split=cfg.dataset.split,
        sample_pct=cfg.dataset.sample_pct,
        seed=cfg.dataset.seed,
    )
    log.info(f"Loaded {len(examples)} questions from {cfg.dataset.name}")

    # Run inference
    results = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    ) as progress:
        task = progress.add_task(
            f"{cfg.model.label} / {cfg.prompt.strategy}",
            total=len(examples),
        )
        for ex in examples:
            output = query_model(
                question=ex["question"],
                model_name=cfg.model.model_name,
                strategy=cfg.prompt.strategy,
                reasoning_trigger=cfg.prompt.reasoning_trigger,
                answer_trigger=cfg.prompt.answer_trigger,
            )
            output["question"] = ex["question"]
            output["ground_truth"] = ex["ground_truth"]
            results.append(output)
            progress.advance(task)

    # Evaluate
    metrics = evaluate_results(results)
    log.info(
        f"Accuracy: {metrics['accuracy']:.1%} ({metrics['correct']}/{metrics['total']})"
    )

    # Save results — use original working dir (not Hydra's output dir)
    original_cwd = hydra.utils.get_original_cwd()
    output_dir = os.path.join(original_cwd, cfg.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    filename = f"{cfg.model.model_name.replace(':', '_')}_{cfg.prompt.strategy}.json"
    output_path = os.path.join(output_dir, filename)

    output_data = {
        "model": cfg.model.label,
        "model_name": cfg.model.model_name,
        "params_b": cfg.model.params_b,
        "strategy": cfg.prompt.strategy,
        "metrics": metrics,
        "results": results,
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    log.info(f"Results saved to {output_path}")

    return metrics["accuracy"]


if __name__ == "__main__":
    main()
