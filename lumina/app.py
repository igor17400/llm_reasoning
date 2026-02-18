"""Lumina — Interactive dashboard for Zero-shot-CoT experiment results."""

import streamlit as st

st.set_page_config(page_title="Lumina", layout="wide")

overview = st.Page("pages/overview.py", title="Overview", default=True)
accuracy = st.Page("pages/accuracy.py", title="Accuracy")
explorer = st.Page("pages/explorer.py", title="Explorer")
comparison = st.Page("pages/comparison.py", title="Comparison")

nav = st.navigation([overview, accuracy, explorer, comparison])
nav.run()
