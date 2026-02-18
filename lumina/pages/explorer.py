"""Explorer — drill into individual questions and inspect reasoning."""

import os
import sys

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import STRATEGY_LABELS, load_results, run_label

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

results = run_data["results"]
correct_count = sum(1 for r in results if r.get("correct"))
total = len(results)

# ── Donut chart

col_chart, col_filter = st.columns([1, 2])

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

with col_filter:
    show_filter = st.radio(
        "Filter questions",
        ["All", "Correct only", "Incorrect only"],
        horizontal=True,
    )

# ── Question cards

for i, r in enumerate(results):
    is_correct = r.get("correct", False)

    if show_filter == "Correct only" and not is_correct:
        continue
    if show_filter == "Incorrect only" and is_correct:
        continue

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

        if r.get("reasoning"):
            st.markdown("**Reasoning (Stage 1):**")
            st.code(r["reasoning"], language=None)

        st.markdown("**Raw output (final):**")
        st.code(r["raw_output"], language=None)
