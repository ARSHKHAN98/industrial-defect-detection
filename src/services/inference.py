"""
Inference service with caching, batching, and performance optimizations.
"""

import base64
import time
from io import BytesIO
from typing import Dict, Any, Optional, Tuple
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..config import settings
from ..models import get_model_loader
from ..services.preprocessing import get_preprocessor
from ..utils import get_logger


logger = get_logger(__name__)


class InferenceCache:
    """Simple in-memory LRU cache for inference results."""
    
    def __init__(self, max_size: int = 100, ttl: int = 300):
        self.max_size = max_size
        self.ttl = ttl
        self._cache: Dict[str, Tuple[float, Any]] = {}
    
    def get(self, key: str) -> Optional[Any]:
        """Get cached result if available and not expired."""
        if key in self._cache:
            timestamp, result = self._cache[key]
            if time.time() - timestamp < self.ttl:
                return result
            else:
                del self._cache[key]
        return None
    
    def set(self, key: str, value: Any):
        """Cache a result with timestamp."""
        # Simple eviction: remove oldest if at capacity
        if len(self._cache) >= self.max_size:
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][0])
            del self._cache[oldest_key]
        
        self._cache[key] = (time.time(), value)
    
    def clear(self):
        """Clear the cache."""
        self._cache.clear()


class InferenceService:
    """
    High-performance inference service with caching and optimization.
    Handles both classification and anomaly detection.
    """
    
    def __init__(self):
        self.model_loader = get_model_loader()
        self.preprocessor = get_preprocessor()
        self.cache = InferenceCache(
            max_size=settings.CACHE_SIZE,
            ttl=settings.CACHE_TTL
        )
    
    async def classify(
        self,
        image_bytes: bytes,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        Perform classification inference.
        
        Args:
            image_bytes: Raw image bytes.
            use_cache: Whether to use cached results.
            
        Returns:
            Dictionary with prediction results.
        """
        # Check cache
        if use_cache:
            cache_key = f"classify_{self.preprocessor.compute_image_hash(image_bytes)}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                logger.debug("Returning cached classification result")
                return cached
        
        # Ensure model is loaded
        if not self.model_loader.has_classifier:
            raise RuntimeError("Classifier model not loaded")
        
        start_time = time.time()
        
        # Preprocess
        input_tensor, _ = self.preprocessor.preprocess_for_classifier(image_bytes)
        input_tensor = input_tensor.unsqueeze(0).to(self.model_loader.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model_loader.classifier_model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        result = {
            'prediction': self.model_loader.idx_to_label[predicted_idx.item()],
            'confidence': round(confidence.item(), 4),
            'inference_time_ms': round(inference_time_ms, 2),
        }
        
        # Cache result
        if use_cache:
            self.cache.set(cache_key, result)
        
        logger.info(
            f"Classification: {result['prediction']} "
            f"(confidence: {result['confidence']:.4f}, "
            f"time: {result['inference_time_ms']:.2f}ms)"
        )
        
        return result
    
    async def classify_with_explanation(
        self,
        image_bytes: bytes
    ) -> Dict[str, Any]:
        """
        Perform classification with Grad-CAM explanation.
        
        Args:
            image_bytes: Raw image bytes.
            
        Returns:
            Dictionary with prediction and explanation.
        """
        # Ensure model is loaded
        if not self.model_loader.has_classifier:
            raise RuntimeError("Classifier model not loaded")
        
        start_time = time.time()
        
        # Preprocess
        input_tensor, original_image = self.preprocessor.preprocess_for_classifier(image_bytes)
        input_tensor = input_tensor.unsqueeze(0).to(self.model_loader.device)
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model_loader.classifier_model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        predicted_label = self.model_loader.idx_to_label[predicted_idx.item()]
        
        # Generate Grad-CAM
        from ..explainability import get_gradcam_for_resnet, apply_heatmap_to_image
        
        gradcam = get_gradcam_for_resnet(self.model_loader.classifier_model)
        heatmap = gradcam.generate(input_tensor, predicted_idx.item())
        
        # Create overlay
        original_resized = original_image.resize((settings.IMAGE_SIZE, settings.IMAGE_SIZE))
        original_np = np.array(original_resized)
        overlay = apply_heatmap_to_image(original_np, heatmap)
        
        # Encode as base64
        overlay_pil = Image.fromarray(overlay)
        buffer = BytesIO()
        overlay_pil.save(buffer, format='PNG')
        heatmap_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        result = {
            'prediction': predicted_label,
            'confidence': round(confidence.item(), 4),
            'inference_time_ms': round(inference_time_ms, 2),
            'explanation_image': f'data:image/png;base64,{heatmap_base64}'
        }
        
        logger.info(
            f"Classification with explanation: {result['prediction']} "
            f"(confidence: {result['confidence']:.4f}, "
            f"time: {result['inference_time_ms']:.2f}ms)"
        )
        
        return result
    
    async def detect_anomaly(
        self,
        image_bytes: bytes,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        Perform anomaly detection inference.
        
        Args:
            image_bytes: Raw image bytes.
            use_cache: Whether to use cached results.
            
        Returns:
            Dictionary with anomaly detection results.
        """
        # Check cache
        if use_cache:
            cache_key = f"anomaly_{self.preprocessor.compute_image_hash(image_bytes)}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                logger.debug("Returning cached anomaly result")
                return cached
        
        # Ensure model is loaded
        if not self.model_loader.has_anomaly_model:
            raise RuntimeError("Anomaly model not loaded")
        
        start_time = time.time()
        
        # Preprocess
        input_tensor, _ = self.preprocessor.preprocess_for_anomaly(image_bytes)
        input_tensor = input_tensor.unsqueeze(0).to(self.model_loader.device)
        
        # Compute reconstruction error
        from ..anomaly_model import compute_reconstruction_error
        
        error = compute_reconstruction_error(
            self.model_loader.anomaly_model,
            input_tensor,
            reduction='mean'
        )
        error_value = error.item()
        
        is_anomaly = error_value > self.model_loader.anomaly_threshold
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        result = {
            'is_anomaly': is_anomaly,
            'reconstruction_error': round(error_value, 6),
            'threshold': round(self.model_loader.anomaly_threshold, 6),
            'status': 'anomaly_detected' if is_anomaly else 'normal',
            'inference_time_ms': round(inference_time_ms, 2),
        }
        
        # Cache result
        if use_cache:
            self.cache.set(cache_key, result)
        
        logger.info(
            f"Anomaly detection: {result['status']} "
            f"(error: {result['reconstruction_error']:.6f}, "
            f"time: {result['inference_time_ms']:.2f}ms)"
        )
        
        return result
    
    async def detect_anomaly_with_heatmap(
        self,
        image_bytes: bytes
    ) -> Dict[str, Any]:
        """
        Perform anomaly detection with error heatmap visualization.
        
        Args:
            image_bytes: Raw image bytes.
            
        Returns:
            Dictionary with anomaly detection and heatmap.
        """
        # Ensure model is loaded
        if not self.model_loader.has_anomaly_model:
            raise RuntimeError("Anomaly model not loaded")
        
        start_time = time.time()
        
        # Preprocess
        input_tensor, original_image = self.preprocessor.preprocess_for_anomaly(image_bytes)
        input_tensor = input_tensor.unsqueeze(0).to(self.model_loader.device)
        
        # Compute per-pixel error
        from ..anomaly_model import compute_reconstruction_error
        from ..explainability import apply_heatmap_to_image
        
        error_map = compute_reconstruction_error(
            self.model_loader.anomaly_model,
            input_tensor,
            reduction='none'
        )
        error_map = error_map.squeeze().cpu().numpy()
        
        # Average across channels and normalize
        error_heatmap = np.mean(error_map, axis=0)
        error_heatmap = (error_heatmap - error_heatmap.min()) / (
            error_heatmap.max() - error_heatmap.min() + 1e-8
        )
        
        # Create overlay
        original_resized = original_image.resize((settings.IMAGE_SIZE, settings.IMAGE_SIZE))
        original_np = np.array(original_resized)
        overlay = apply_heatmap_to_image(original_np, error_heatmap, alpha=0.6)
        
        # Compute overall score
        overall_error = np.mean(error_map ** 2)
        is_anomaly = overall_error > self.model_loader.anomaly_threshold
        
        # Encode as base64
        overlay_pil = Image.fromarray(overlay)
        buffer = BytesIO()
        overlay_pil.save(buffer, format='PNG')
        heatmap_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        result = {
            'is_anomaly': is_anomaly,
            'reconstruction_error': round(float(overall_error), 6),
            'threshold': round(self.model_loader.anomaly_threshold, 6),
            'status': 'anomaly_detected' if is_anomaly else 'normal',
            'inference_time_ms': round(inference_time_ms, 2),
            'error_heatmap': f'data:image/png;base64,{heatmap_base64}'
        }
        
        logger.info(
            f"Anomaly detection with heatmap: {result['status']} "
            f"(error: {result['reconstruction_error']:.6f}, "
            f"time: {result['inference_time_ms']:.2f}ms)"
        )
        
        return result


# Global inference service instance
_inference_service: Optional[InferenceService] = None


@lru_cache()
def get_inference_service() -> InferenceService:
    """Get or create the global inference service instance."""
    global _inference_service
    if _inference_service is None:
        _inference_service = InferenceService()
    return _inference_service
