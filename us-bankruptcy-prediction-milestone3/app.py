"""Streamlit app: US corporate bankruptcy prediction (ECON 3916). Reads outputs/test_metrics.csv from the notebook."""
import pandas as pd
import streamlit as st

st.title("US Corporate Bankruptcy Prediction")
st.caption("ECON 3916 · Haojin Teng · Lombardo et al. (2022) data, NYSE/NASDAQ firms. Predictive, not causal.")

metrics = pd.read_csv("outputs/test_metrics.csv").set_index("model")
st.subheader("Test-set performance of the two models")
st.bar_chart(metrics, stack=False)
