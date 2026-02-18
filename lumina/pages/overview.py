"""Overview — landing page with experiment summary."""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import STRATEGY_LABELS, load_results

st.title("Lumina")
st.caption("Visualizing LLM reasoning")

data = load_results()

if not data:
    st.warning("No result files found in `results/`. Run experiments first.")
    st.stop()

# ── Summary table

st.header("Experiment Runs")

for d in data:
    acc = d["metrics"]["accuracy"] * 100
    strategy = STRATEGY_LABELS.get(d["strategy"], d["strategy"])
    col1, col2, col3, col4 = st.columns([3, 2, 2, 2])
    col1.markdown(f"**{d['model']}**")
    col2.markdown(f"`{strategy}`")
    col3.markdown(f"**{acc:.1f}%** accuracy")
    col4.markdown(f"{d['metrics']['correct']}/{d['metrics']['total']} correct")

st.divider()

st.markdown(
    """
    ### How to use

    - **Accuracy** — Interactive charts comparing accuracy across models and strategies
    - **Explorer** — Drill into individual questions to inspect reasoning chains and outputs

    Use the sidebar to navigate between pages.
    """
)
