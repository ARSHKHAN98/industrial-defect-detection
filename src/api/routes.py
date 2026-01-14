"""
API routes for v1 endpoints.
"""

import uuid
from typing import Optional

from fastapi import APIRouter, File, UploadFile, HTTPException, Header, Depends

from ..config import settings
from ..models import get_model_loader
from ..services import get_inference_service
from ..utils import (
    validate_image_file,
    ImageValidationError,
    get_logger,
    metrics,
    set_request_id,
)
from .schemas import (
    ClassificationResponse,
    ClassificationExplanationResponse,
    AnomalyResponse,
    AnomalyHeatmapResponse,
)


logger = get_logger(__name__)
router = APIRouter(prefix='/v1', tags=['inference'])


async def verify_api_key(x_api_key: Optional[str] = Header(None)) -> bool:
    """Verify API key if configured."""
    if settings.API_KEY:
        if not x_api_key or x_api_key != settings.API_KEY:
            raise HTTPException(status_code=401, detail='Invalid or missing API key')
    return True


async def get_request_id(
    x_request_id: Optional[str] = Header(None)
) -> str:
    """Get or generate request ID."""
    request_id = x_request_id or str(uuid.uuid4())
    set_request_id(request_id)
    return request_id


@router.post('/infer', response_model=ClassificationResponse)
async def infer(
    file: UploadFile = File(...),
    _: bool = Depends(verify_api_key),
    request_id: str = Depends(get_request_id),
):
    """
    Perform image classification inference.
    
    Upload an image and get a prediction with confidence score.
    
    **Returns:**
    - prediction: Predicted class label
    - confidence: Confidence score (0-1)
    - inference_time_ms: Inference time in milliseconds
    """
    endpoint = 'classify'
    
    try:
        with metrics.time_inference(endpoint):
            # Validate image
            try:
                image_bytes = await validate_image_file(file)
            except ImageValidationError as e:
                metrics.record_error(endpoint, 'validation_error')
                raise HTTPException(status_code=400, detail=str(e))
            
            # Get inference service
            inference_service = get_inference_service()
            
            # Perform inference
            result = await inference_service.classify(image_bytes)
            
            metrics.record_request(endpoint, 'success')
            return result
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Inference failed: {e}", exc_info=True)
        metrics.record_error(endpoint, 'inference_error')
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")


@router.post('/infer/explain', response_model=ClassificationExplanationResponse)
async def infer_with_explanation(
    file: UploadFile = File(...),
    _: bool = Depends(verify_api_key),
    request_id: str = Depends(get_request_id),
):
    """
    Perform classification inference with Grad-CAM visual explanation.
    
    Returns prediction along with a heatmap showing which regions
    influenced the model's decision.
    
    **Returns:**
    - prediction: Predicted class label
    - confidence: Confidence score (0-1)
    - inference_time_ms: Inference time in milliseconds
    - explanation_image: Base64-encoded heatmap overlay
    """
    endpoint = 'classify_explain'
    
    try:
        with metrics.time_inference(endpoint):
            # Validate image
            try:
                image_bytes = await validate_image_file(file)
            except ImageValidationError as e:
                metrics.record_error(endpoint, 'validation_error')
                raise HTTPException(status_code=400, detail=str(e))
            
            # Get inference service
            inference_service = get_inference_service()
            
            # Perform inference
            result = await inference_service.classify_with_explanation(image_bytes)
            
            metrics.record_request(endpoint, 'success')
            return result
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Inference with explanation failed: {e}", exc_info=True)
        metrics.record_error(endpoint, 'inference_error')
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")


@router.post('/anomaly', response_model=AnomalyResponse)
async def detect_anomaly(
    file: UploadFile = File(...),
    _: bool = Depends(verify_api_key),
    request_id: str = Depends(get_request_id),
):
    """
    Perform unsupervised anomaly detection.
    
    Detects anomalies based on reconstruction error without requiring
    labeled defect examples.
    
    **Returns:**
    - is_anomaly: Whether an anomaly was detected
    - reconstruction_error: Reconstruction error score
    - threshold: Threshold used for detection
    - status: 'normal' or 'anomaly_detected'
    - inference_time_ms: Inference time in milliseconds
    """
    endpoint = 'anomaly'
    
    try:
        with metrics.time_inference(endpoint):
            # Validate image
            try:
                image_bytes = await validate_image_file(file)
            except ImageValidationError as e:
                metrics.record_error(endpoint, 'validation_error')
                raise HTTPException(status_code=400, detail=str(e))
            
            # Get inference service
            inference_service = get_inference_service()
            
            # Perform inference
            result = await inference_service.detect_anomaly(image_bytes)
            
            metrics.record_request(endpoint, 'success')
            return result
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Anomaly detection failed: {e}", exc_info=True)
        metrics.record_error(endpoint, 'inference_error')
        raise HTTPException(status_code=500, detail=f"Anomaly detection failed: {str(e)}")


@router.post('/anomaly/heatmap', response_model=AnomalyHeatmapResponse)
async def detect_anomaly_with_heatmap(
    file: UploadFile = File(...),
    _: bool = Depends(verify_api_key),
    request_id: str = Depends(get_request_id),
):
    """
    Perform anomaly detection with error heatmap visualization.
    
    Returns anomaly detection result along with a heatmap showing
    which regions have high reconstruction error.
    
    **Returns:**
    - is_anomaly: Whether an anomaly was detected
    - reconstruction_error: Reconstruction error score
    - threshold: Threshold used for detection
    - status: 'normal' or 'anomaly_detected'
    - inference_time_ms: Inference time in milliseconds
    - error_heatmap: Base64-encoded error heatmap
    """
    endpoint = 'anomaly_heatmap'
    
    try:
        with metrics.time_inference(endpoint):
            # Validate image
            try:
                image_bytes = await validate_image_file(file)
            except ImageValidationError as e:
                metrics.record_error(endpoint, 'validation_error')
                raise HTTPException(status_code=400, detail=str(e))
            
            # Get inference service
            inference_service = get_inference_service()
            
            # Perform inference
            result = await inference_service.detect_anomaly_with_heatmap(image_bytes)
            
            metrics.record_request(endpoint, 'success')
            return result
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Anomaly heatmap generation failed: {e}", exc_info=True)
        metrics.record_error(endpoint, 'inference_error')
        raise HTTPException(status_code=500, detail=f"Anomaly detection failed: {str(e)}")
