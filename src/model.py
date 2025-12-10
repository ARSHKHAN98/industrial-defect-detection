"""
Model definition for industrial defect detection using ResNet18.
"""

import torch.nn as nn
from torchvision import models


def create_resnet18_classifier(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """
    Creates a ResNet18 model with a modified final layer for binary classification.
    
    Args:
        num_classes: Number of output classes (default 2: normal/defective).
        pretrained: Whether to load ImageNet pretrained weights.
        
    Returns:
        Modified ResNet18 model ready for fine-tuning.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    
    # Replace the final fully connected layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    
    return model

