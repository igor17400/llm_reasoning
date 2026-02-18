"""Explorer — drill into individual questions and inspect reasoning."""

import os
import re
import sys

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import STRATEGY_LABELS, load_results, run_label

EXTRACTION_REGEX = r"-?\d[\d,]*\.?\d*"

st.header("Question Explorer")

data = load_results()
if not data:
    st.warning("No result files found in `results/`. Run experiments first.")
    st.stop()

# ── Sidebar filters

all_models = sorted({d["model"] for d in data})
all_strategies = sorted({d["strategy"] for d in data})

selected_models = st.sidebar.multiselect("Models", all_models, default=all_models)
selected_strategies = st.sidebar.multiselect(
    "Strategies", all_strategies, default=all_strategies
)

filtered = [
    d
    for d in data
    if d["model"] in selected_models and d["strategy"] in selected_strategies
]

if not filtered:
    st.info("No results match the current filters.")
    st.stop()

# ── Run selector

run_options = {run_label(d): d for d in filtered}
selected_run = st.selectbox("Select run", list(run_options.keys()))
run_data = run_options[selected_run]

is_cot = run_data["strategy"] == "zero_shot_cot"
results = run_data["results"]
correct_count = sum(1 for r in results if r.get("correct"))
total = len(results)

# ── Controls row

col_chart, col_controls = st.columns([1, 2])

with col_chart:
    fig = go.Figure(
        go.Pie(
            values=[correct_count, total - correct_count],
            labels=["Correct", "Incorrect"],
            hole=0.6,
            marker=dict(colors=["#2ecc71", "#e74c3c"]),
            textinfo="value",
            hovertemplate="%{label}: %{value}/%{percent}<extra></extra>",
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(t=10, b=10, l=10, r=10),
        annotations=[
            dict(
                text=f"{correct_count}/{total}",
                x=0.5,
                y=0.5,
                font_size=20,
                showarrow=False,
            )
        ],
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

with col_controls:
    show_filter = st.radio(
        "Filter questions",
        ["All", "Correct only", "Incorrect only"],
        horizontal=True,
    )
    max_samples = st.slider(
        "Max samples to display",
        min_value=1,
        max_value=total,
        value=total,
    )

# ── Question cards

displayed = 0
for i, r in enumerate(results):
    if displayed >= max_samples:
        break

    is_correct = r.get("correct", False)

    if show_filter == "Correct only" and not is_correct:
        continue
    if show_filter == "Incorrect only" and is_correct:
        continue

    displayed += 1
    icon = "\u2705" if is_correct else "\u274c"
    with st.expander(f"{icon} Q{i + 1}: {r['question'][:100]}...", expanded=False):
        st.markdown(f"**Question:** {r['question']}")

        col1, col2 = st.columns(2)
        col1.metric("Ground truth", r["ground_truth"])
        col2.metric(
            "Extracted answer",
            r.get("extracted_answer", "N/A"),
            delta="Correct" if is_correct else "Wrong",
            delta_color="normal" if is_correct else "inverse",
        )

        st.divider()

        if is_cot:
            # ── Stage 1: Reasoning extraction
            st.markdown("**Stage 1 — Reasoning extraction**")
            stage1_prompt = f"Q: {r['question']}\nA: Let's think step by step."
            st.markdown("*Prompt:*")
            st.code(stage1_prompt, language=None)
            st.markdown("*Model response:*")
            st.code(r.get("reasoning", ""), language=None)

            st.divider()

            # ── Stage 2: Answer extraction
            st.markdown("**Stage 2 — Answer extraction**")
            st.markdown("*Prompt (reasoning + answer trigger):*")
            st.code(r["prompt"], language=None)
            st.markdown("*Model response:*")
            st.code(r["raw_output"], language=None)
        else:
            # ── Single stage: direct zero-shot
            st.markdown("**Single stage — Direct answer**")
            st.markdown("*Prompt:*")
            st.code(r["prompt"], language=None)
            st.markdown("*Model response:*")
            st.code(r["raw_output"], language=None)

        st.divider()

        # ── Answer extraction breakdown
        st.markdown("**Answer extraction**")
        raw = r["raw_output"]
        all_numbers = re.findall(EXTRACTION_REGEX, raw)
        extracted = r.get("extracted_answer", "N/A")

        st.markdown(
            f"Regex pattern: `{EXTRACTION_REGEX}`  \n"
            f"All numbers found: `{all_numbers}`  \n"
            f"Selected (last match): **`{extracted}`**  \n"
            f"Ground truth: **`{r['ground_truth']}`**"
        )
