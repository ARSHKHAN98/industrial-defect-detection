"""
API routes for v1 endpoints.
"""

import asyncio
import uuid
from io import BytesIO
from typing import Optional, List

from fastapi import APIRouter, File, UploadFile, HTTPException, Header, Depends, Query, BackgroundTasks
from fastapi.responses import Response

from ..config import settings
from ..models import get_model_loader
from ..services import (
    get_inference_service,
    get_batch_store,
    get_artifact_store,
    get_limiter,
    ConcurrencyContext,
    JobStatus,
    ImageResult,
)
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
    BatchSubmitResponse,
    BatchStatusResponse,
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
    limiter = get_limiter()
    
    try:
        async with ConcurrencyContext(limiter):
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
    mode: str = Query("inline", regex="^(inline|url)$"),
    _: bool = Depends(verify_api_key),
    request_id: str = Depends(get_request_id),
):
    """
    Perform classification inference with Grad-CAM visual explanation.
    
    Returns prediction along with a heatmap showing which regions
    influenced the model's decision.
    
    **Query Parameters:**
    - mode: 'inline' (base64 in response) or 'url' (artifact URL)
    
    **Returns:**
    - prediction: Predicted class label
    - confidence: Confidence score (0-1)
    - inference_time_ms: Inference time in milliseconds
    - explanation_image: Base64-encoded heatmap (if mode=inline)
    - explanation_url: URL to fetch heatmap (if mode=url)
    """
    endpoint = 'classify_explain'
    limiter = get_limiter()
    
    try:
        async with ConcurrencyContext(limiter):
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
                
                # Handle mode
                if mode == "url":
                    # Extract base64 data and save as artifact
                    explanation_data = result['explanation_image']
                    if explanation_data.startswith('data:image/png;base64,'):
                        import base64
                        image_data = base64.b64decode(explanation_data.split(',')[1])
                        
                        # Check size
                        size_mb = len(image_data) / (1024 * 1024)
                        if size_mb > settings.MAX_ARTIFACT_SIZE_MB:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Artifact too large ({size_mb:.1f}MB > {settings.MAX_ARTIFACT_SIZE_MB}MB)"
                            )
                        
                        artifact_store = get_artifact_store()
                        artifact_id = artifact_store.save_artifact(image_data, "png")
                        
                        # Replace with URL
                        del result['explanation_image']
                        result['explanation_url'] = f"/v1/artifacts/{artifact_id}"
                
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
    limiter = get_limiter()
    
    try:
        async with ConcurrencyContext(limiter):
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
    mode: str = Query("inline", regex="^(inline|url)$"),
    _: bool = Depends(verify_api_key),
    request_id: str = Depends(get_request_id),
):
    """
    Perform anomaly detection with error heatmap visualization.
    
    Returns anomaly detection result along with a heatmap showing
    which regions have high reconstruction error.
    
    **Query Parameters:**
    - mode: 'inline' (base64 in response) or 'url' (artifact URL)
    
    **Returns:**
    - is_anomaly: Whether an anomaly was detected
    - reconstruction_error: Reconstruction error score
    - threshold: Threshold used for detection
    - status: 'normal' or 'anomaly_detected'
    - inference_time_ms: Inference time in milliseconds
    - error_heatmap: Base64-encoded heatmap (if mode=inline)
    - heatmap_url: URL to fetch heatmap (if mode=url)
    """
    endpoint = 'anomaly_heatmap'
    limiter = get_limiter()
    
    try:
        async with ConcurrencyContext(limiter):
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
                
                # Handle mode
                if mode == "url":
                    # Extract base64 data and save as artifact
                    heatmap_data = result['error_heatmap']
                    if heatmap_data.startswith('data:image/png;base64,'):
                        import base64
                        image_data = base64.b64decode(heatmap_data.split(',')[1])
                        
                        # Check size
                        size_mb = len(image_data) / (1024 * 1024)
                        if size_mb > settings.MAX_ARTIFACT_SIZE_MB:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Artifact too large ({size_mb:.1f}MB > {settings.MAX_ARTIFACT_SIZE_MB}MB)"
                            )
                        
                        artifact_store = get_artifact_store()
                        artifact_id = artifact_store.save_artifact(image_data, "png")
                        
                        # Replace with URL
                        del result['error_heatmap']
                        result['heatmap_url'] = f"/v1/artifacts/{artifact_id}"
                
                metrics.record_request(endpoint, 'success')
                return result
                
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Anomaly heatmap generation failed: {e}", exc_info=True)
        metrics.record_error(endpoint, 'inference_error')
        raise HTTPException(status_code=500, detail=f"Anomaly detection failed: {str(e)}")


# Batch inference endpoints

async def process_batch_job(job_id: str, images: List[tuple]):
    """
    Background task to process batch job.
    
    Args:
        job_id: Batch job ID.
        images: List of (filename, image_bytes) tuples.
    """
    batch_store = get_batch_store()
    inference_service = get_inference_service()
    
    try:
        await batch_store.update_job_status(job_id, JobStatus.PROCESSING)
        
        for filename, image_bytes in images:
            try:
                # Perform inference
                result_dict = await inference_service.classify(image_bytes, use_cache=False)
                
                # Add result
                result = ImageResult(
                    filename=filename,
                    prediction=result_dict['prediction'],
                    confidence=result_dict['confidence'],
                    inference_time_ms=result_dict['inference_time_ms']
                )
                await batch_store.add_result(job_id, result)
                
            except Exception as e:
                logger.error(f"Batch job {job_id} - failed to process {filename}: {e}")
                result = ImageResult(
                    filename=filename,
                    error=str(e)
                )
                await batch_store.add_result(job_id, result)
        
        await batch_store.update_job_status(job_id, JobStatus.SUCCESS)
        logger.info(f"Batch job {job_id} completed successfully")
        
    except Exception as e:
        logger.error(f"Batch job {job_id} failed: {e}", exc_info=True)
        await batch_store.update_job_status(job_id, JobStatus.FAILED, error=str(e))


@router.post('/batch', response_model=BatchSubmitResponse)
async def submit_batch(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    _: bool = Depends(verify_api_key),
    request_id: str = Depends(get_request_id),
):
    """
    Submit a batch of images for async processing.
    
    **Returns:**
    - job_id: Unique job identifier
    - status: Initial status (QUEUED)
    - total_images: Number of images submitted
    """
    endpoint = 'batch_submit'
    
    try:
        # Validate batch size
        if len(files) > settings.MAX_BATCH_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Batch size ({len(files)}) exceeds maximum ({settings.MAX_BATCH_SIZE})"
            )
        
        if len(files) == 0:
            raise HTTPException(status_code=400, detail="No files provided")
        
        # Validate and read all images
        images = []
        for file in files:
            try:
                image_bytes = await validate_image_file(file)
                images.append((file.filename, image_bytes))
            except ImageValidationError as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid image '{file.filename}': {str(e)}"
                )
        
        # Create batch job
        batch_store = get_batch_store()
        job_id = await batch_store.create_job(len(images))
        
        # Schedule background processing
        background_tasks.add_task(process_batch_job, job_id, images)
        
        metrics.record_request(endpoint, 'success')
        logger.info(f"Submitted batch job {job_id} with {len(images)} images")
        
        return {
            "job_id": job_id,
            "status": JobStatus.QUEUED,
            "total_images": len(images)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch submission failed: {e}", exc_info=True)
        metrics.record_error(endpoint, 'submission_error')
        raise HTTPException(status_code=500, detail=f"Batch submission failed: {str(e)}")


@router.get('/batch/{job_id}', response_model=BatchStatusResponse)
async def get_batch_status(
    job_id: str,
    _: bool = Depends(verify_api_key),
    request_id: str = Depends(get_request_id),
):
    """
    Get status and results of a batch job.
    
    **Returns:**
    - job_id: Job identifier
    - status: Current status (QUEUED, PROCESSING, SUCCESS, FAILED)
    - total_images: Total number of images
    - completed_images: Number of processed images
    - results: List of results (if completed)
    - error_message: Error message (if failed)
    """
    endpoint = 'batch_status'
    
    try:
        batch_store = get_batch_store()
        job = await batch_store.get_job(job_id)
        
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        
        metrics.record_request(endpoint, 'success')
        
        return {
            "job_id": job.job_id,
            "status": job.status,
            "total_images": job.total_images,
            "completed_images": job.completed_images,
            "results": job.results if job.status == JobStatus.SUCCESS else None,
            "error_message": job.error_message,
            "created_at": job.created_at.isoformat(),
            "updated_at": job.updated_at.isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get batch status: {e}", exc_info=True)
        metrics.record_error(endpoint, 'retrieval_error')
        raise HTTPException(status_code=500, detail=f"Failed to get status: {str(e)}")


# Artifact endpoints

@router.get('/artifacts/{artifact_id}')
async def get_artifact(
    artifact_id: str,
    _: bool = Depends(verify_api_key),
):
    """
    Retrieve an artifact (heatmap/visualization) by ID.
    
    **Returns:**
    - PNG image
    """
    try:
        artifact_store = get_artifact_store()
        data = artifact_store.get_artifact(artifact_id)
        
        if not data:
            raise HTTPException(status_code=404, detail="Artifact not found")
        
        return Response(content=data, media_type="image/png")
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to retrieve artifact: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to retrieve artifact")
