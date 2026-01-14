"""
Model loading and management with caching and performance optimizations.
"""

import json
import os
import time
from typing import Optional, Dict, Any
import torch
import torch.nn as nn
from functools import lru_cache

from ..config import settings
from ..utils import get_logger, metrics


logger = get_logger(__name__)


class ModelLoader:
    """
    Manages model loading with caching and performance optimizations.
    Models are loaded once at startup and cached for fast inference.
    """
    
    def __init__(self):
        self._device: Optional[torch.device] = None
        self._classifier_model: Optional[nn.Module] = None
        self._anomaly_model: Optional[nn.Module] = None
        self._idx_to_label: Optional[Dict[int, str]] = None
        self._anomaly_threshold: Optional[float] = None
        self._anomaly_config: Optional[Dict[str, Any]] = None
        self._models_loaded = False
    
    @property
    def device(self) -> torch.device:
        """Get compute device (GPU/CPU)."""
        if self._device is None:
            if settings.DEVICE == 'cuda':
                self._device = torch.device('cuda')
            elif settings.DEVICE == 'cpu':
                self._device = torch.device('cpu')
            else:  # auto
                self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            logger.info(f"Using device: {self._device}")
        return self._device
    
    def load_classifier(self, force_reload: bool = False) -> bool:
        """
        Load classifier model and label encoder.
        
        Args:
            force_reload: Force reload even if already loaded.
            
        Returns:
            True if loaded successfully, False otherwise.
        """
        if self._classifier_model is not None and not force_reload:
            return True
        
        try:
            start_time = time.time()
            
            # Check if files exist
            if not os.path.exists(settings.ENCODER_PATH):
                logger.warning(f"Label encoder not found at {settings.ENCODER_PATH}")
                return False
            
            if not os.path.exists(settings.MODEL_PATH):
                logger.warning(f"Model not found at {settings.MODEL_PATH}")
                return False
            
            # Load label encoder
            with open(settings.ENCODER_PATH, 'r') as f:
                encoder_data = json.load(f)
            self._idx_to_label = {int(k): v for k, v in encoder_data['idx_to_label'].items()}
            num_classes = len(self._idx_to_label)
            
            # Import here to avoid circular imports
            from ..model import create_resnet18_classifier
            
            # Load model
            self._classifier_model = create_resnet18_classifier(
                num_classes=num_classes,
                pretrained=False
            )
            
            state_dict = torch.load(settings.MODEL_PATH, map_location=self.device)
            self._classifier_model.load_state_dict(state_dict)
            self._classifier_model = self._classifier_model.to(self.device)
            self._classifier_model.eval()
            
            # Disable gradient computation for inference
            for param in self._classifier_model.parameters():
                param.requires_grad = False
            
            load_time = time.time() - start_time
            metrics.record_model_load_time('classifier', load_time)
            
            logger.info(
                f"Classifier loaded successfully in {load_time:.2f}s "
                f"({num_classes} classes, device: {self.device})"
            )
            return True
            
        except Exception as e:
            logger.error(f"Failed to load classifier: {e}", exc_info=True)
            return False
    
    def load_anomaly_model(self, force_reload: bool = False) -> bool:
        """
        Load anomaly detection model.
        
        Args:
            force_reload: Force reload even if already loaded.
            
        Returns:
            True if loaded successfully, False otherwise.
        """
        if self._anomaly_model is not None and not force_reload:
            return True
        
        try:
            start_time = time.time()
            
            # Check if files exist
            if not os.path.exists(settings.ANOMALY_CONFIG_PATH):
                logger.warning(f"Anomaly config not found at {settings.ANOMALY_CONFIG_PATH}")
                return False
            
            if not os.path.exists(settings.ANOMALY_MODEL_PATH):
                logger.warning(f"Anomaly model not found at {settings.ANOMALY_MODEL_PATH}")
                return False
            
            # Load config
            with open(settings.ANOMALY_CONFIG_PATH, 'r') as f:
                self._anomaly_config = json.load(f)
            
            self._anomaly_threshold = self._anomaly_config['threshold']
            latent_dim = self._anomaly_config.get('latent_dim', 128)
            
            # Import here to avoid circular imports
            from ..anomaly_model import create_autoencoder
            
            # Load model
            self._anomaly_model = create_autoencoder(latent_dim=latent_dim)
            
            state_dict = torch.load(settings.ANOMALY_MODEL_PATH, map_location=self.device)
            self._anomaly_model.load_state_dict(state_dict)
            self._anomaly_model = self._anomaly_model.to(self.device)
            self._anomaly_model.eval()
            
            # Disable gradient computation for inference
            for param in self._anomaly_model.parameters():
                param.requires_grad = False
            
            load_time = time.time() - start_time
            metrics.record_model_load_time('anomaly', load_time)
            
            logger.info(
                f"Anomaly model loaded successfully in {load_time:.2f}s "
                f"(threshold: {self._anomaly_threshold:.6f}, device: {self.device})"
            )
            return True
            
        except Exception as e:
            logger.error(f"Failed to load anomaly model: {e}", exc_info=True)
            return False
    
    def load_all_models(self):
        """Load all available models at startup."""
        logger.info("Loading models...")
        
        classifier_loaded = self.load_classifier()
        anomaly_loaded = self.load_anomaly_model()
        
        if classifier_loaded or anomaly_loaded:
            self._models_loaded = True
            logger.info("Model loading complete")
        else:
            logger.warning("No models could be loaded")
    
    @property
    def classifier_model(self) -> Optional[nn.Module]:
        """Get classifier model."""
        return self._classifier_model
    
    @property
    def anomaly_model(self) -> Optional[nn.Module]:
        """Get anomaly model."""
        return self._anomaly_model
    
    @property
    def idx_to_label(self) -> Optional[Dict[int, str]]:
        """Get label mapping."""
        return self._idx_to_label
    
    @property
    def anomaly_threshold(self) -> Optional[float]:
        """Get anomaly detection threshold."""
        return self._anomaly_threshold
    
    @property
    def anomaly_config(self) -> Optional[Dict[str, Any]]:
        """Get anomaly model config."""
        return self._anomaly_config
    
    @property
    def has_classifier(self) -> bool:
        """Check if classifier is loaded."""
        return self._classifier_model is not None
    
    @property
    def has_anomaly_model(self) -> bool:
        """Check if anomaly model is loaded."""
        return self._anomaly_model is not None
    
    @property
    def models_loaded(self) -> bool:
        """Check if any models are loaded."""
        return self._models_loaded


# Global model loader instance
_model_loader: Optional[ModelLoader] = None


@lru_cache()
def get_model_loader() -> ModelLoader:
    """Get or create the global model loader instance."""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
    return _model_loader
