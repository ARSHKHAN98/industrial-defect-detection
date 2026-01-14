"""
Pydantic schemas for request/response validation.
"""

from typing import Optional, List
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
    explanation_image: Optional[str] = None
    explanation_url: Optional[str] = None


class AnomalyResponse(BaseModel):
    """Anomaly detection response."""
    is_anomaly: bool
    reconstruction_error: float
    threshold: float
    status: str
    inference_time_ms: float


class AnomalyHeatmapResponse(AnomalyResponse):
    """Anomaly detection with heatmap response."""
    error_heatmap: Optional[str] = None
    heatmap_url: Optional[str] = None


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None
    request_id: Optional[str] = None


class ImageResultSchema(BaseModel):
    """Result for a single image in a batch."""
    filename: str
    prediction: Optional[str] = None
    confidence: Optional[float] = None
    error: Optional[str] = None
    inference_time_ms: Optional[float] = None


class BatchSubmitResponse(BaseModel):
    """Batch submission response."""
    job_id: str
    status: str
    total_images: int


class BatchStatusResponse(BaseModel):
    """Batch status response."""
    job_id: str
    status: str
    total_images: int
    completed_images: int
    results: Optional[List[ImageResultSchema]] = None
    error_message: Optional[str] = None
    created_at: str
    updated_at: str
