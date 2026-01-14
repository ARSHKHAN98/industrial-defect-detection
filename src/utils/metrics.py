"""
Prometheus metrics for observability.
"""

from typing import Dict, Optional
from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry
import time

from ..config import settings


# Create registry
registry = CollectorRegistry()

# Metrics
inference_requests_total = Counter(
    'inference_requests_total',
    'Total number of inference requests',
    ['endpoint', 'status'],
    registry=registry
)

inference_latency_seconds = Histogram(
    'inference_latency_seconds',
    'Inference request latency in seconds',
    ['endpoint'],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
    registry=registry
)

model_load_time_seconds = Gauge(
    'model_load_time_seconds',
    'Time taken to load models',
    ['model_type'],
    registry=registry
)

active_requests = Gauge(
    'active_requests',
    'Number of currently active requests',
    registry=registry
)

inference_errors_total = Counter(
    'inference_errors_total',
    'Total number of inference errors',
    ['endpoint', 'error_type'],
    registry=registry
)

concurrency_saturation_total = Counter(
    'concurrency_saturation_total',
    'Total number of requests rejected due to concurrency limits',
    registry=registry
)

batch_jobs_total = Counter(
    'batch_jobs_total',
    'Total number of batch jobs',
    ['status'],
    registry=registry
)


class MetricsCollector:
    """Helper class for collecting metrics."""
    
    def __init__(self):
        self.enabled = settings.ENABLE_METRICS
    
    def record_request(self, endpoint: str, status: str):
        """Record an inference request."""
        if self.enabled:
            inference_requests_total.labels(endpoint=endpoint, status=status).inc()
    
    def record_error(self, endpoint: str, error_type: str):
        """Record an error."""
        if self.enabled:
            inference_errors_total.labels(endpoint=endpoint, error_type=error_type).inc()
            
            # Track saturation separately
            if error_type == 'saturated':
                concurrency_saturation_total.inc()
    
    def record_model_load_time(self, model_type: str, duration: float):
        """Record model loading time."""
        if self.enabled:
            model_load_time_seconds.labels(model_type=model_type).set(duration)
    
    def time_inference(self, endpoint: str):
        """Context manager for timing inference requests."""
        return InferenceTimer(endpoint, self.enabled)


class InferenceTimer:
    """Context manager for timing operations."""
    
    def __init__(self, endpoint: str, enabled: bool = True):
        self.endpoint = endpoint
        self.enabled = enabled
        self.start_time: Optional[float] = None
    
    def __enter__(self):
        if self.enabled:
            self.start_time = time.time()
            active_requests.inc()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.enabled:
            active_requests.dec()
            if self.start_time:
                duration = time.time() - self.start_time
                inference_latency_seconds.labels(endpoint=self.endpoint).observe(duration)


# Global metrics instance
metrics = MetricsCollector()


def record_inference_latency(endpoint: str, duration: float):
    """Record inference latency."""
    if settings.ENABLE_METRICS:
        inference_latency_seconds.labels(endpoint=endpoint).observe(duration)


def record_error(endpoint: str, error_type: str):
    """Record an error."""
    if settings.ENABLE_METRICS:
        inference_errors_total.labels(endpoint=endpoint, error_type=error_type).inc()
