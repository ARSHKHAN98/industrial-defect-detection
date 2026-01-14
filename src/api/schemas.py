"""
Pydantic schemas for request/response validation.
"""

from typing import Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    models: dict


class ClassificationResponse(BaseModel):
    """Classification inference response."""
    prediction: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    inference_time_ms: float


class ClassificationExplanationResponse(ClassificationResponse):
    """Classification with explanation response."""
    explanation_image: str


class AnomalyResponse(BaseModel):
    """Anomaly detection response."""
    is_anomaly: bool
    reconstruction_error: float
    threshold: float
    status: str
    inference_time_ms: float


class AnomalyHeatmapResponse(AnomalyResponse):
    """Anomaly detection with heatmap response."""
    error_heatmap: str


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None
    request_id: Optional[str] = None
