"""
Central configuration for the Industrial Defect Detector.

All hyperparameters and paths in one place for easy tuning.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class ModelConfig:
    """Configuration for model architecture."""
    num_classes: int = 2
    pretrained: bool = True
    image_size: int = 224
    
    # Autoencoder
    latent_dim: int = 128


@dataclass
class TrainingConfig:
    """Configuration for training."""
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 1e-4
    val_split: float = 0.2
    random_seed: int = 42
    
    # Anomaly training
    anomaly_epochs: int = 50
    anomaly_lr: float = 1e-3
    threshold_percentile: float = 95.0


@dataclass
class DataConfig:
    """Configuration for data loading."""
    image_size: Tuple[int, int] = (224, 224)
    num_workers: int = 2
    
    # ImageNet normalization
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class InferenceConfig:
    """Configuration for inference."""
    default_model_path: str = "outputs/model.pth"
    default_encoder_path: str = "outputs/label_encoder.json"
    default_anomaly_model: str = "outputs/anomaly/anomaly_model.pth"
    default_anomaly_config: str = "outputs/anomaly/anomaly_config.json"
    
    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000


# Default configurations
MODEL_CONFIG = ModelConfig()
TRAINING_CONFIG = TrainingConfig()
DATA_CONFIG = DataConfig()
INFERENCE_CONFIG = InferenceConfig()

