"""
api/main.py
-----------
FastAPI backend that loads the trained scikit-learn pipeline and exposes
it as a REST API.

Run locally with:
    uvicorn api.main:app --reload

Then open http://127.0.0.1:8000/docs for interactive Swagger docs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.schemas import HealthResponse, PredictionRequest, PredictionResponse  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

app = FastAPI(
    title="Breast Cancer Diagnosis API",
    description=(
        "Predicts whether a breast tumor is benign or malignant from 30 "
        "cell-nuclei measurements, using a scikit-learn pipeline trained on "
        "the Wisconsin Breast Cancer dataset."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # fine for a local demo; restrict this in production
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_model_name = None


def load_artifacts() -> None:
    """Load the trained pipeline and metadata into memory once, at startup."""
    global _model, _model_name

    if not MODEL_PATH.exists():
        logger.warning(
            "No trained model found at %s. Run `python src/train_model.py` first.",
            MODEL_PATH,
        )
        return

    _model = joblib.load(MODEL_PATH)
    if METRICS_PATH.exists():
        _model_name = json.loads(METRICS_PATH.read_text()).get("model_name", "unknown")
    logger.info("Model loaded from %s", MODEL_PATH)


@app.on_event("startup")
def startup_event() -> None:
    load_artifacts()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        model_name=_model_name,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Train it first with `python src/train_model.py`.",
        )

    # PredictionRequest fields are declared in the exact order expected by
    # the sklearn pipeline (see src/schemas.py and src/train_model.py).
    features = np.array([list(request.model_dump().values())])

    probabilities = _model.predict_proba(features)[0]
    # scikit-learn's load_breast_cancer encodes classes as 0=malignant, 1=benign
    malignant_probability, benign_probability = float(probabilities[0]), float(probabilities[1])
    diagnosis = "benign" if benign_probability >= malignant_probability else "malignant"

    return PredictionResponse(
        diagnosis=diagnosis,
        malignant_probability=round(malignant_probability, 4),
        benign_probability=round(benign_probability, 4),
        model_name=_model_name or "unknown",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
