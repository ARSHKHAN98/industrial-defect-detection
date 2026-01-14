"""
Environment-based configuration for the inference platform.
"""

import os
from functools import lru_cache
from typing import Optional


class Settings:
    """Application settings loaded from environment variables."""
    
    # Server
    HOST: str = os.getenv('HOST', '0.0.0.0')
    PORT: int = int(os.getenv('PORT', '8000'))
    ENV: str = os.getenv('ENV', 'production')
    DEBUG: bool = os.getenv('DEBUG', 'false').lower() == 'true'
    
    # Security
    API_KEY: Optional[str] = os.getenv('API_KEY')
    API_KEY_HEADER: str = os.getenv('API_KEY_HEADER', 'X-API-Key')
    CORS_ORIGINS: list = os.getenv('CORS_ORIGINS', '*').split(',')
    
    # Model paths
    MODEL_PATH: str = os.getenv('MODEL_PATH', 'outputs/model.pth')
    ENCODER_PATH: str = os.getenv('ENCODER_PATH', 'outputs/label_encoder.json')
    ANOMALY_MODEL_PATH: str = os.getenv('ANOMALY_MODEL_PATH', 'outputs/anomaly/anomaly_model.pth')
    ANOMALY_CONFIG_PATH: str = os.getenv('ANOMALY_CONFIG_PATH', 'outputs/anomaly/anomaly_config.json')
    ONNX_MODEL_PATH: Optional[str] = os.getenv('ONNX_MODEL_PATH')
    
    # Inference settings
    IMAGE_SIZE: int = int(os.getenv('IMAGE_SIZE', '224'))
    MAX_IMAGE_SIZE_MB: int = int(os.getenv('MAX_IMAGE_SIZE_MB', '10'))
    ALLOWED_FORMATS: set = {'image/jpeg', 'image/jpg', 'image/png', 'image/bmp'}
    DEVICE: str = os.getenv('DEVICE', 'auto')  # 'auto', 'cuda', 'cpu'
    
    # Performance
    INFERENCE_TIMEOUT: int = int(os.getenv('INFERENCE_TIMEOUT', '30'))
    MAX_BATCH_SIZE: int = int(os.getenv('MAX_BATCH_SIZE', '32'))
    CACHE_SIZE: int = int(os.getenv('CACHE_SIZE', '100'))
    CACHE_TTL: int = int(os.getenv('CACHE_TTL', '300'))  # seconds
    WORKER_POOL_SIZE: int = int(os.getenv('WORKER_POOL_SIZE', '4'))
    MAX_CONCURRENT_REQUESTS: int = int(os.getenv('MAX_CONCURRENT_REQUESTS', '10'))
    
    # Artifacts
    ARTIFACTS_PATH: str = os.getenv('ARTIFACTS_PATH', './artifacts')
    MAX_ARTIFACT_SIZE_MB: int = int(os.getenv('MAX_ARTIFACT_SIZE_MB', '5'))
    
    # Observability
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
    ENABLE_METRICS: bool = os.getenv('ENABLE_METRICS', 'true').lower() == 'true'
    METRICS_PORT: int = int(os.getenv('METRICS_PORT', '9090'))
    REQUEST_ID_HEADER: str = 'X-Request-ID'
    
    # Image normalization (ImageNet)
    NORMALIZE_MEAN: tuple = (0.485, 0.456, 0.406)
    NORMALIZE_STD: tuple = (0.229, 0.224, 0.225)
    
    @property
    def max_image_size_bytes(self) -> int:
        """Convert MB to bytes."""
        return self.MAX_IMAGE_SIZE_MB * 1024 * 1024
    
    @property
    def is_production(self) -> bool:
        """Check if running in production."""
        return self.ENV == 'production'


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


settings = get_settings()
