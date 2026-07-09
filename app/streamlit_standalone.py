"""
app/streamlit_standalone.py
----------------------------
A fully self-contained version of the Breast Cancer Diagnosis Predictor.

Unlike app/streamlit_app.py, this version does NOT call a separate FastAPI
backend over the network. Instead, it trains/loads the model directly in
the same process and predicts locally.

Why this version exists:
    Deploying a separate backend (e.g. on Render, Railway, Fly.io) usually
    requires phone/card verification, which isn't accessible to everyone.
    This version lets you deploy the whole project with a single, free
    service: Streamlit Community Cloud (https://share.streamlit.io),
    which only requires a GitHub account to sign up.

Run locally with:
    streamlit run app/streamlit_standalone.py

Deploy on Streamlit Community Cloud by pointing the "main file path" to:
    app/streamlit_standalone.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from sklearn.datasets import load_breast_cancer

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.train_model import build_pipeline, evaluate, load_data  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

st.set_page_config(page_title="Breast Cancer Diagnosis Predictor", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="Training model (only happens once)...")
def get_trained_model():
    """Train the pipeline once and cache it for the lifetime of the app.

    Training this model takes well under a second, so doing it at startup
    (instead of loading a pre-saved .joblib file) keeps the repo free of
    binary artifacts and means there's nothing to go stale.
    """
    X, y, feature_names, target_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = build_pipeline("logistic_regression")
    pipeline.fit(X_train, y_train)
    metrics = evaluate(pipeline, X_test, y_test)
    return pipeline, feature_names, target_names, metrics


model, feature_names, target_names, metrics = get_trained_model()

st.title("🩺 Breast Cancer Diagnosis Predictor")
st.write(
    "Enter cell-nuclei measurements from a tumor biopsy to predict whether it is "
    "**benign** or **malignant**, using a scikit-learn model trained on the "
    "Wisconsin Breast Cancer dataset."
)

dataset = load_breast_cancer()
data_min = dataset.data.min(axis=0)
data_max = dataset.data.max(axis=0)
data_mean = dataset.data.mean(axis=0)


def step_for(min_value: float, max_value: float) -> float:
    """Pick a sensible +/- increment for a feature based on its value range."""
    span = max_value - min_value
    if span <= 1:
        return 0.001
    if span <= 10:
        return 0.01
    if span <= 100:
        return 0.1
    return 1.0


groups = {
    "Mean values": feature_names[0:10],
    "Standard error": feature_names[10:20],
    "Worst (largest) values": feature_names[20:30],
}

with st.sidebar:
    st.header("About")
    st.write(
        "This is a self-contained deployment: the model trains once when "
        "the app starts and every prediction happens locally, with no "
        "separate backend to manage."
    )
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
        f_min, f_max = float(data_min[idx]), float(data_max[idx])
        with cols[i % 5]:
            inputs[feature] = st.number_input(
                label=feature,
                min_value=f_min,
                max_value=f_max,
                value=min(max(default_value, f_min), f_max),
                step=step_for(f_min, f_max),
                format="%.4f",
                key=f"input_{feature}",
                help=f"Valid range: {f_min:.4f} – {f_max:.4f}",
            )

st.divider()

if st.button("🔍 Predict", type="primary", use_container_width=True):
    features = [[inputs[name] for name in feature_names]]
    probabilities = model.predict_proba(features)[0]
    malignant_probability, benign_probability = float(probabilities[0]), float(probabilities[1])
    diagnosis = "benign" if benign_probability >= malignant_probability else "malignant"

    col1, col2 = st.columns(2)
    with col1:
        if diagnosis == "malignant":
            st.error(f"### Diagnosis: {diagnosis.upper()}")
        else:
            st.success(f"### Diagnosis: {diagnosis.upper()}")
    with col2:
        st.metric("Malignant probability", f"{malignant_probability:.1%}")
        st.metric("Benign probability", f"{benign_probability:.1%}")
