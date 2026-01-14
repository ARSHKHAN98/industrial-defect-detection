"""
Image preprocessing service with caching and validation.
"""

import hashlib
from io import BytesIO
from typing import Optional, Tuple
from functools import lru_cache

import torch
from PIL import Image
from torchvision import transforms

from ..config import settings
from ..utils import get_logger


logger = get_logger(__name__)


class ImagePreprocessor:
    """Handles image preprocessing with caching for repeated requests."""
    
    def __init__(self):
        self._classifier_transform = self._create_classifier_transform()
        self._anomaly_transform = self._create_anomaly_transform()
    
    def _create_classifier_transform(self) -> transforms.Compose:
        """Create transform pipeline for classifier."""
        return transforms.Compose([
            transforms.Resize((settings.IMAGE_SIZE, settings.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=settings.NORMALIZE_MEAN,
                std=settings.NORMALIZE_STD
            )
        ])
    
    def _create_anomaly_transform(self) -> transforms.Compose:
        """Create transform pipeline for anomaly detection."""
        return transforms.Compose([
            transforms.Resize((settings.IMAGE_SIZE, settings.IMAGE_SIZE)),
            transforms.ToTensor(),
        ])
    
    def preprocess_for_classifier(
        self,
        image_bytes: bytes
    ) -> Tuple[torch.Tensor, Image.Image]:
        """
        Preprocess image for classifier inference.
        
        Args:
            image_bytes: Raw image bytes.
            
        Returns:
            Tuple of (preprocessed tensor, original PIL image).
        """
        try:
            # Load image
            image = Image.open(BytesIO(image_bytes)).convert('RGB')
            
            # Apply transforms
            tensor = self._classifier_transform(image)
            
            return tensor, image
            
        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            raise ValueError(f"Failed to preprocess image: {e}")
    
    def preprocess_for_anomaly(
        self,
        image_bytes: bytes
    ) -> Tuple[torch.Tensor, Image.Image]:
        """
        Preprocess image for anomaly detection.
        
        Args:
            image_bytes: Raw image bytes.
            
        Returns:
            Tuple of (preprocessed tensor, original PIL image).
        """
        try:
            # Load image
            image = Image.open(BytesIO(image_bytes)).convert('RGB')
            
            # Apply transforms
            tensor = self._anomaly_transform(image)
            
            return tensor, image
            
        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            raise ValueError(f"Failed to preprocess image: {e}")
    
    @staticmethod
    def compute_image_hash(image_bytes: bytes) -> str:
        """
        Compute hash of image for caching.
        
        Args:
            image_bytes: Raw image bytes.
            
        Returns:
            SHA256 hash of the image.
        """
        return hashlib.sha256(image_bytes).hexdigest()


# Global preprocessor instance
_preprocessor: Optional[ImagePreprocessor] = None


@lru_cache()
def get_preprocessor() -> ImagePreprocessor:
    """Get or create the global preprocessor instance."""
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = ImagePreprocessor()
    return _preprocessor
