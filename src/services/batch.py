"""
Batch job management for async processing.
"""

import asyncio
import uuid
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from ..utils import get_logger


logger = get_logger(__name__)


class JobStatus(str, Enum):
    """Batch job status states."""
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


@dataclass
class ImageResult:
    """Result for a single image in a batch."""
    filename: str
    prediction: Optional[str] = None
    confidence: Optional[float] = None
    error: Optional[str] = None
    inference_time_ms: Optional[float] = None


@dataclass
class BatchJob:
    """Batch inference job."""
    job_id: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    total_images: int
    completed_images: int = 0
    results: List[ImageResult] = field(default_factory=list)
    error_message: Optional[str] = None


class BatchJobStore:
    """
    Interface for storing batch jobs.
    Currently in-memory; designed to be swapped with Redis.
    """
    
    def __init__(self):
        self._jobs: Dict[str, BatchJob] = {}
        self._lock = asyncio.Lock()
    
    async def create_job(self, total_images: int) -> str:
        """
        Create a new batch job.
        
        Args:
            total_images: Number of images in the batch.
            
        Returns:
            Job ID.
        """
        job_id = str(uuid.uuid4())
        now = datetime.utcnow()
        
        job = BatchJob(
            job_id=job_id,
            status=JobStatus.QUEUED,
            created_at=now,
            updated_at=now,
            total_images=total_images,
            completed_images=0,
            results=[]
        )
        
        async with self._lock:
            self._jobs[job_id] = job
        
        logger.info(f"Created batch job {job_id} with {total_images} images")
        return job_id
    
    async def get_job(self, job_id: str) -> Optional[BatchJob]:
        """Get job by ID."""
        async with self._lock:
            return self._jobs.get(job_id)
    
    async def update_job_status(self, job_id: str, status: JobStatus, error: Optional[str] = None):
        """Update job status."""
        async with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.status = status
                job.updated_at = datetime.utcnow()
                if error:
                    job.error_message = error
                logger.info(f"Updated job {job_id} status to {status}")
    
    async def add_result(self, job_id: str, result: ImageResult):
        """Add a result to the job."""
        async with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.results.append(result)
                job.completed_images += 1
                job.updated_at = datetime.utcnow()
    
    async def cleanup_old_jobs(self, max_age_seconds: int = 3600):
        """
        Clean up old jobs (for memory management).
        In production, Redis would handle TTL automatically.
        
        Args:
            max_age_seconds: Maximum age of jobs to keep.
        """
        now = datetime.utcnow()
        to_delete = []
        
        async with self._lock:
            for job_id, job in self._jobs.items():
                age = (now - job.created_at).total_seconds()
                if age > max_age_seconds and job.status in [JobStatus.SUCCESS, JobStatus.FAILED]:
                    to_delete.append(job_id)
            
            for job_id in to_delete:
                del self._jobs[job_id]
        
        if to_delete:
            logger.info(f"Cleaned up {len(to_delete)} old batch jobs")


# Global store instance
_batch_store: Optional[BatchJobStore] = None


def get_batch_store() -> BatchJobStore:
    """Get or create the global batch job store."""
    global _batch_store
    if _batch_store is None:
        _batch_store = BatchJobStore()
    return _batch_store
