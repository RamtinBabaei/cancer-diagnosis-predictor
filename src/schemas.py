"""
schemas.py
----------
Pydantic models shared by the FastAPI backend (and, indirectly, by the
Streamlit frontend, which builds a payload matching this shape).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """
    The 30 numeric features of the Breast Cancer Wisconsin dataset.
    Values are typically the mean, standard error, and "worst" (largest)
    measurements for 10 underlying cell-nuclei characteristics.
    """

    mean_radius: float = Field(..., description="Mean of distances from center to points on the perimeter")
    mean_texture: float
    mean_perimeter: float
    mean_area: float
    mean_smoothness: float
    mean_compactness: float
    mean_concavity: float
    mean_concave_points: float
    mean_symmetry: float
    mean_fractal_dimension: float

    radius_error: float
    texture_error: float
    perimeter_error: float
    area_error: float
    smoothness_error: float
    compactness_error: float
    concavity_error: float
    concave_points_error: float
    symmetry_error: float
    fractal_dimension_error: float

    worst_radius: float
    worst_texture: float
    worst_perimeter: float
    worst_area: float
    worst_smoothness: float
    worst_compactness: float
    worst_concavity: float
    worst_concave_points: float
    worst_symmetry: float
    worst_fractal_dimension: float

    class Config:
        json_schema_extra = {
            "example": {
                "mean_radius": 14.13, "mean_texture": 19.29, "mean_perimeter": 91.97,
                "mean_area": 654.89, "mean_smoothness": 0.096, "mean_compactness": 0.104,
                "mean_concavity": 0.089, "mean_concave_points": 0.048, "mean_symmetry": 0.181,
                "mean_fractal_dimension": 0.063, "radius_error": 0.405, "texture_error": 1.217,
                "perimeter_error": 2.866, "area_error": 40.34, "smoothness_error": 0.007,
                "compactness_error": 0.025, "concavity_error": 0.032, "concave_points_error": 0.012,
                "symmetry_error": 0.021, "fractal_dimension_error": 0.004, "worst_radius": 16.27,
                "worst_texture": 25.68, "worst_perimeter": 107.26, "worst_area": 880.58,
                "worst_smoothness": 0.132, "worst_compactness": 0.254, "worst_concavity": 0.272,
                "worst_concave_points": 0.115, "worst_symmetry": 0.290, "worst_fractal_dimension": 0.084,
            }
        }


class PredictionResponse(BaseModel):
    diagnosis: str = Field(..., description="'benign' or 'malignant'")
    malignant_probability: float
    benign_probability: float
    model_name: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
