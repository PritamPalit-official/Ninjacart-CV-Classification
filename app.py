"""Interactive Streamlit Computer-Vision Benchmark Cockpit (Ninjacart)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS_JSON = ROOT / "results_summary.json"
IMAGES_DIR = ROOT / "images"

st.set_page_config(
    page_title="Ninjacart CV Vegetable Classification",
    page_icon="🍅",
    layout="wide",
)

summary = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
models_info = summary.get("models", {})
splits = summary.get("split_sizes", {})

st.title("Ninjacart Fresh-Produce Computer Vision Classification Cockpit")
st.caption("4-Class Produce & Market Noise Classifier · Custom CNN vs. Transfer Learning (VGG / ResNet / MobileNet)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Train / Val / Test", f"{splits.get('train', 0)} / {splits.get('val', 0)} / {splits.get('test', 0)}")
k2.metric("Input Resolution", f"{summary.get('img_size', [128, 128])[0]} px")
k3.metric("Best Architecture", str(summary.get("best_model", "MobileNetV2")))
k4.metric("Models Benchmarked", f"{len(models_info)}")

t1, t2 = st.tabs(["1. Model Accuracy & Class Benchmark", "2. Training Curves & Confusion Matrices"])
with t1:
    if isinstance(models_info, dict) and models_info:
        rows = []
        for m_name, metrics in models_info.items():
            if isinstance(metrics, dict):
                rows.append({"Model": m_name, **metrics})
        if rows:
            mdf = pd.DataFrame(rows)
            st.dataframe(mdf, use_container_width=True, hide_index=True)
            num_cols = [c for c in mdf.columns if c != "Model" and pd.api.types.is_numeric_dtype(mdf[c])]
            if num_cols:
                st.bar_chart(mdf.set_index("Model")[num_cols[0]])
    counts = summary.get("counts", {})
    if counts:
        st.subheader("Dataset Class Counts")
        st.json(counts)

with t2:
    imgs = sorted(IMAGES_DIR.glob("*.png")) if IMAGES_DIR.exists() else []
    for i in range(0, len(imgs), 2):
        cols = st.columns(2)
        for j, p in enumerate(imgs[i : i + 2]):
            cols[j].image(str(p), caption=p.name, use_container_width=True)
