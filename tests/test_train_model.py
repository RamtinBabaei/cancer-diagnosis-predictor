"""
Tests for src/train_model.py — pure model logic, no API or UI involved.

Run with:
    pytest tests/test_train_model.py -v
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.train_model import build_pipeline, evaluate, load_data  # noqa: E402
from sklearn.model_selection import train_test_split


def test_load_data_shapes():
    X, y, feature_names, target_names = load_data()
    assert X.shape[0] == y.shape[0]
    assert X.shape[1] == 30
    assert len(feature_names) == 30
    assert set(target_names) == {"malignant", "benign"}


def test_pipeline_achieves_high_accuracy():
    X, y, _, _ = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline("logistic_regression")
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)

    # This is a well-studied, fairly separable dataset — a properly trained
    # model should comfortably clear 90% accuracy and ROC-AUC.
    assert metrics["accuracy"] > 0.90
    assert metrics["roc_auc"] > 0.90


def test_random_forest_pipeline_also_works():
    X, y, _, _ = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline("random_forest")
    pipeline.fit(X_train, y_train)
    metrics = evaluate(pipeline, X_test, y_test)

    assert metrics["accuracy"] > 0.85
