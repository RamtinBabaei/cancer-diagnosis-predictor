"""
train_model.py
---------------
Trains a breast cancer diagnosis classifier on the Wisconsin Breast Cancer
dataset (bundled with scikit-learn, no download required) and saves the
fitted pipeline + metadata to disk.

Run directly to (re)train the model:

    python src/train_model.py

This will create:
    models/model.joblib        - the fitted sklearn Pipeline (scaler + classifier)
    models/feature_names.json  - ordered list of the 30 input feature names
    models/metrics.json        - evaluation metrics on the held-out test set
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
RANDOM_STATE = 42


def load_data() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Load the Breast Cancer Wisconsin dataset bundled with scikit-learn."""
    dataset = load_breast_cancer()
    return dataset.data, dataset.target, list(dataset.feature_names), list(dataset.target_names)


def build_pipeline(model_name: str = "logistic_regression") -> Pipeline:
    """Build a scaler + classifier pipeline.

    `model_name` can be "logistic_regression" (default, interpretable) or
    "random_forest" (usually slightly higher recall on this dataset).
    """
    if model_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        )
    else:
        classifier = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def evaluate(pipeline: Pipeline, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
    """Compute standard classification metrics on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "test_set_size": int(len(y_test)),
    }


def train_and_save(model_name: str = "logistic_regression") -> dict[str, Any]:
    """Full training pipeline: load data, split, train, evaluate, persist artifacts."""
    X, y, feature_names, target_names = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    logger.info("Training %s on %d samples (%d features)...",
                model_name, len(X_train), X.shape[1])
    pipeline = build_pipeline(model_name)
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    logger.info("Evaluation metrics: %s", metrics)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODELS_DIR / "model.joblib")
    (MODELS_DIR / "feature_names.json").write_text(json.dumps(feature_names, indent=2))
    (MODELS_DIR / "metrics.json").write_text(json.dumps(
        {"model_name": model_name, "target_names": target_names, **metrics}, indent=2
    ))

    logger.info("Artifacts saved to %s", MODELS_DIR)
    return metrics


if __name__ == "__main__":
    train_and_save()
