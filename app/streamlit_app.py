"""
app/streamlit_app.py
---------------------
Interactive frontend for the Breast Cancer Diagnosis API.

Run locally with:
    streamlit run app/streamlit_app.py

Requires the FastAPI backend to be running separately:
    uvicorn api.main:app --reload
"""

from __future__ import annotations

import json
from pathlib import Path

import requests
import streamlit as st
from sklearn.datasets import load_breast_cancer

API_URL = "http://127.0.0.1:8000"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

st.set_page_config(page_title="Breast Cancer Diagnosis Predictor", page_icon="🩺", layout="wide")

st.title("🩺 Breast Cancer Diagnosis Predictor")
st.write(
    "Enter cell-nuclei measurements from a tumor biopsy to predict whether it is "
    "**benign** or **malignant**. Powered by a scikit-learn model served through FastAPI."
)

# --- Load reference data (only to pre-fill sensible default values / ranges) ---
dataset = load_breast_cancer()
feature_names = list(dataset.feature_names)
data_min = dataset.data.min(axis=0)
data_max = dataset.data.max(axis=0)
data_mean = dataset.data.mean(axis=0)

# Group features into their three natural categories for a cleaner layout.
groups = {
    "Mean values": feature_names[0:10],
    "Standard error": feature_names[10:20],
    "Worst (largest) values": feature_names[20:30],
}

with st.sidebar:
    st.header("About")
    st.write(
        "This demo loads a pre-trained model on the Wisconsin Breast Cancer "
        "dataset (569 samples, 30 features). Adjust the sliders and click "
        "**Predict** to see the model's diagnosis."
    )
    if (MODELS_DIR / "metrics.json").exists():
        metrics = json.loads((MODELS_DIR / "metrics.json").read_text())
        st.subheader("Model metrics (test set)")
        st.json(metrics)

    if st.button("Load a random sample from the dataset"):
        import random

        idx = random.randint(0, len(dataset.data) - 1)
        st.session_state["sample"] = dataset.data[idx]
        st.session_state["sample_label"] = dataset.target_names[dataset.target[idx]]

if "sample_label" in st.session_state:
    st.info(f"Loaded a real sample — true label: **{st.session_state['sample_label']}**")

inputs: dict[str, float] = {}
sample = st.session_state.get("sample")

for group_name, group_features in groups.items():
    st.subheader(group_name)
    cols = st.columns(5)
    for i, feature in enumerate(group_features):
        idx = feature_names.index(feature)
        default_value = float(sample[idx]) if sample is not None else float(data_mean[idx])
        with cols[i % 5]:
            inputs[feature] = st.number_input(
                label=feature,
                min_value=float(data_min[idx]),
                max_value=float(data_max[idx]) * 1.2,
                value=default_value,
                format="%.4f",
                key=f"input_{feature}",
            )

st.divider()

if st.button("🔍 Predict", type="primary", use_container_width=True):
    # Map dataset feature names (with spaces) to the API's field names (with underscores).
    payload = {name.replace(" ", "_"): value for name, value in inputs.items()}

    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        response.raise_for_status()
        result = response.json()

        col1, col2 = st.columns(2)
        with col1:
            if result["diagnosis"] == "malignant":
                st.error(f"### Diagnosis: {result['diagnosis'].upper()}")
            else:
                st.success(f"### Diagnosis: {result['diagnosis'].upper()}")
        with col2:
            st.metric("Malignant probability", f"{result['malignant_probability']:.1%}")
            st.metric("Benign probability", f"{result['benign_probability']:.1%}")

    except requests.exceptions.ConnectionError:
        st.error(
            "Could not reach the API. Make sure it's running with:\n\n"
            "`uvicorn api.main:app --reload`"
        )
    except requests.exceptions.HTTPError as exc:
        st.error(f"API returned an error: {exc}")
