"""
Concurrency control for inference requests.
"""

import asyncio
from typing import Optional

from ..config import settings
from ..utils import get_logger, metrics


logger = get_logger(__name__)


class ConcurrencyLimiter:
    """
    Global concurrency limiter using asyncio.Semaphore.
    Provides backpressure when system is saturated.
    """
    
    def __init__(self, max_concurrent: int):
        self.max_concurrent = max_concurrent
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self._active_count = 0
        self._rejected_count = 0
        logger.info(f"Concurrency limiter initialized with max={max_concurrent}")
    
    async def acquire(self, timeout: Optional[float] = None) -> bool:
        """
        Try to acquire a slot for inference.
        
        Args:
            timeout: Optional timeout in seconds.
            
        Returns:
            True if acquired, False if saturated.
        """
        try:
            if timeout:
                await asyncio.wait_for(self.semaphore.acquire(), timeout=timeout)
            else:
                # Non-blocking check
                acquired = self.semaphore.locked()
                if acquired:
                    self._rejected_count += 1
                    metrics.record_error("concurrency", "saturated")
                    logger.warning(f"Concurrency limit reached ({self.max_concurrent})")
                    return False
                await self.semaphore.acquire()
            
            self._active_count += 1
            return True
            
        except asyncio.TimeoutError:
            self._rejected_count += 1
            metrics.record_error("concurrency", "timeout")
            logger.warning("Concurrency acquire timeout")
            return False
    
    def release(self):
        """Release a slot."""
        self.semaphore.release()
        self._active_count = max(0, self._active_count - 1)
    
    @property
    def active_count(self) -> int:
        """Get current active request count."""
        return self._active_count
    
    @property
    def rejected_count(self) -> int:
        """Get total rejected request count."""
        return self._rejected_count
    
    @property
    def available_slots(self) -> int:
        """Get available slots."""
        return self.max_concurrent - self._active_count


# Global limiter instance
_limiter: Optional[ConcurrencyLimiter] = None


def get_limiter() -> ConcurrencyLimiter:
    """Get or create the global concurrency limiter."""
    global _limiter
    if _limiter is None:
        max_concurrent = settings.MAX_CONCURRENT_REQUESTS
        _limiter = ConcurrencyLimiter(max_concurrent)
    return _limiter


class ConcurrencyContext:
    """Context manager for concurrency control."""
    
    def __init__(self, limiter: ConcurrencyLimiter, timeout: Optional[float] = None):
        self.limiter = limiter
        self.timeout = timeout
        self.acquired = False
    
    async def __aenter__(self):
        self.acquired = await self.limiter.acquire(timeout=self.timeout)
        if not self.acquired:
            from fastapi import HTTPException
            raise HTTPException(
                status_code=429,
                detail="System is at capacity. Please retry later."
            )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.acquired:
            self.limiter.release()
