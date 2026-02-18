"""Comparison — side-by-side view of zero-shot vs zero-shot-CoT on the same questions."""

import os
import re
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import STRATEGY_LABELS, load_results

EXTRACTION_REGEX = r"-?\d[\d,]*\.?\d*"

st.header("Strategy Comparison")
st.caption("Side-by-side: does \"Let's think step by step\" make a difference?")

data = load_results()
if not data:
    st.warning("No result files found in `results/`. Run experiments first.")
    st.stop()

# ── Build lookup: model -> strategy -> run data

runs_by_model: dict[str, dict[str, dict]] = {}
for d in data:
    model = d["model"]
    strategy = d["strategy"]
    if model not in runs_by_model:
        runs_by_model[model] = {}
    runs_by_model[model][strategy] = d

# Only show models that have both strategies
comparable_models = [
    m for m, strategies in runs_by_model.items()
    if "zero_shot" in strategies and "zero_shot_cot" in strategies
]

if not comparable_models:
    st.info(
        "Need both zero-shot and zero-shot-CoT results for the same model to compare. "
        "Run both strategies for at least one model."
    )
    st.stop()

# ── Model selector

selected_model = st.selectbox("Model", comparable_models)

zs_run = runs_by_model[selected_model]["zero_shot"]
cot_run = runs_by_model[selected_model]["zero_shot_cot"]

# Match questions by text (both runs use the same seed/sample)
zs_by_q = {r["question"]: r for r in zs_run["results"]}
cot_by_q = {r["question"]: r for r in cot_run["results"]}
common_questions = [q for q in zs_by_q if q in cot_by_q]

if not common_questions:
    st.warning("No overlapping questions found between the two runs.")
    st.stop()

# ── Summary metrics

zs_correct = sum(1 for q in common_questions if zs_by_q[q].get("correct"))
cot_correct = sum(1 for q in common_questions if cot_by_q[q].get("correct"))
total = len(common_questions)

col1, col2, col3 = st.columns(3)
col1.metric("Questions", total)
col2.metric("Zero-shot accuracy", f"{zs_correct / total * 100:.1f}%")
col3.metric(
    "Zero-shot-CoT accuracy",
    f"{cot_correct / total * 100:.1f}%",
    delta=f"{(cot_correct - zs_correct) / total * 100:+.1f}pp",
)

# ── Controls

show_filter = st.radio(
    "Filter",
    ["All", "CoT improved", "CoT worsened", "Both correct", "Both wrong"],
    horizontal=True,
)
max_samples = st.slider(
    "Max samples to display",
    min_value=1,
    max_value=total,
    value=min(total, 10),
)

# ── Question-by-question comparison

displayed = 0
for i, question in enumerate(common_questions):
    if displayed >= max_samples:
        break

    zs = zs_by_q[question]
    cot = cot_by_q[question]
    zs_ok = zs.get("correct", False)
    cot_ok = cot.get("correct", False)

    # Apply filter
    if show_filter == "CoT improved" and not (cot_ok and not zs_ok):
        continue
    if show_filter == "CoT worsened" and not (zs_ok and not cot_ok):
        continue
    if show_filter == "Both correct" and not (zs_ok and cot_ok):
        continue
    if show_filter == "Both wrong" and not (not zs_ok and not cot_ok):
        continue

    displayed += 1

    # Status tag
    if cot_ok and not zs_ok:
        tag = "\U0001f4c8 CoT improved"
    elif zs_ok and not cot_ok:
        tag = "\U0001f4c9 CoT worsened"
    elif zs_ok and cot_ok:
        tag = "\u2705 Both correct"
    else:
        tag = "\u274c Both wrong"

    with st.expander(f"{tag} | Q{i + 1}: {question[:90]}...", expanded=False):
        st.markdown(f"**Question:** {question}")
        st.markdown(f"**Ground truth:** `{zs['ground_truth']}`")

        st.divider()

        left, right = st.columns(2)

        # ── Left: Zero-shot
        with left:
            st.subheader("Zero-shot")
            zs_icon = "\u2705" if zs_ok else "\u274c"
            st.markdown(f"Result: {zs_icon} `{zs.get('extracted_answer', 'N/A')}`")

            st.markdown("*Prompt:*")
            st.code(zs["prompt"], language=None)

            st.markdown("*Model response:*")
            st.code(zs["raw_output"], language=None)

            zs_numbers = re.findall(EXTRACTION_REGEX, zs["raw_output"])
            st.caption(
                f"Numbers found: `{zs_numbers}` — selected (last): "
                f"**`{zs.get('extracted_answer', 'N/A')}`**"
            )

        # ── Right: Zero-shot-CoT
        with right:
            st.subheader("Zero-shot-CoT")
            cot_icon = "\u2705" if cot_ok else "\u274c"
            st.markdown(f"Result: {cot_icon} `{cot.get('extracted_answer', 'N/A')}`")

            st.markdown("*Stage 1 prompt:*")
            stage1 = f"Q: {question}\nA: Let's think step by step."
            st.code(stage1, language=None)

            st.markdown("*Stage 1 response (reasoning):*")
            st.code(cot.get("reasoning", ""), language=None)

            st.markdown("*Stage 2 prompt:*")
            st.code(cot["prompt"], language=None)

            st.markdown("*Stage 2 response:*")
            st.code(cot["raw_output"], language=None)

            cot_numbers = re.findall(EXTRACTION_REGEX, cot["raw_output"])
            st.caption(
                f"Numbers found: `{cot_numbers}` — selected (last): "
                f"**`{cot.get('extracted_answer', 'N/A')}`**"
            )
