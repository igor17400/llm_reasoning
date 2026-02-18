"""Accuracy — interactive charts comparing models and strategies."""

import os
import sys

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import STRATEGY_COLOURS, STRATEGY_LABELS, load_results, run_label

st.header("Accuracy")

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

# ── Metric cards

cols = st.columns(len(filtered))
for col, d in zip(cols, filtered):
    acc = d["metrics"]["accuracy"] * 100
    col.metric(
        run_label(d),
        f"{acc:.1f}%",
        help=f"{d['metrics']['correct']}/{d['metrics']['total']} correct",
    )

# ── Grouped bar chart

st.subheader("Model Comparison")

models_in_chart: dict[str, dict[str, float]] = {}
for d in filtered:
    label = d["model"]
    if label not in models_in_chart:
        models_in_chart[label] = {}
    models_in_chart[label][d["strategy"]] = d["metrics"]["accuracy"] * 100

model_order = sorted(
    models_in_chart.keys(),
    key=lambda m: next(d["params_b"] for d in data if d["model"] == m),
)
strategies_present = sorted({s for m in models_in_chart.values() for s in m})

fig = go.Figure()
for strategy in strategies_present:
    values = [models_in_chart[m].get(strategy, 0) for m in model_order]
    fig.add_trace(
        go.Bar(
            name=STRATEGY_LABELS.get(strategy, strategy),
            x=model_order,
            y=values,
            marker_color=STRATEGY_COLOURS.get(strategy, "#999"),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        )
    )

fig.update_layout(
    barmode="group",
    yaxis_title="Accuracy (%)",
    xaxis_title="Model",
    yaxis=dict(
        range=[0, max(v for m in models_in_chart.values() for v in m.values()) + 15]
    ),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    height=450,
    margin=dict(t=60),
)

st.plotly_chart(fig, use_container_width=True)

# ── Per-model delta

if "zero_shot" in strategies_present and "zero_shot_cot" in strategies_present:
    st.subheader("CoT Improvement")
    st.caption('Accuracy change when adding "Let\'s think step by step"')

    delta_models = [
        m
        for m in model_order
        if "zero_shot" in models_in_chart[m] and "zero_shot_cot" in models_in_chart[m]
    ]

    if delta_models:
        deltas = [
            models_in_chart[m]["zero_shot_cot"] - models_in_chart[m]["zero_shot"]
            for m in delta_models
        ]
        colours = ["#2ecc71" if d >= 0 else "#e74c3c" for d in deltas]

        fig_delta = go.Figure(
            go.Bar(
                x=delta_models,
                y=deltas,
                marker_color=colours,
                text=[f"{d:+.1f}pp" for d in deltas],
                textposition="outside",
            )
        )
        fig_delta.update_layout(
            yaxis_title="Accuracy change (pp)",
            xaxis_title="Model",
            height=350,
            margin=dict(t=20),
            showlegend=False,
        )
        st.plotly_chart(fig_delta, use_container_width=True)
