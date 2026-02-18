"""Shared data loading and constants for Lumina."""

import json
import os

import streamlit as st

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

STRATEGY_LABELS = {"zero_shot": "Zero-shot", "zero_shot_cot": "Zero-shot-CoT"}
STRATEGY_COLOURS = {"zero_shot": "#636EFA", "zero_shot_cot": "#EF553B"}


def _results_fingerprint() -> str:
    """Return a string that changes whenever result files are added, removed, or modified."""
    if not os.path.isdir(RESULTS_DIR):
        return ""
    entries = []
    for fname in sorted(os.listdir(RESULTS_DIR)):
        if fname.endswith(".json"):
            path = os.path.join(RESULTS_DIR, fname)
            entries.append(f"{fname}:{os.path.getmtime(path)}")
    return "|".join(entries)


@st.cache_data
def _load_results(_fingerprint: str) -> list[dict]:
    """Load all result JSON files from the results directory."""
    data = []
    if not os.path.isdir(RESULTS_DIR):
        return data
    for fname in sorted(os.listdir(RESULTS_DIR)):
        if fname.endswith(".json"):
            with open(os.path.join(RESULTS_DIR, fname)) as f:
                data.append(json.load(f))
    return data


def load_results() -> list[dict]:
    """Load results, automatically invalidating cache when files change."""
    return _load_results(_results_fingerprint())


def run_label(d: dict) -> str:
    """Human-readable label for a run."""
    return f"{d['model']} — {STRATEGY_LABELS.get(d['strategy'], d['strategy'])}"
