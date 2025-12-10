"""
Convolutional Autoencoder for unsupervised anomaly detection.

Train only on normal images. Anomalies are detected by high reconstruction error.
"""

import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):
    """
    Convolutional Autoencoder for anomaly detection.
    
    Architecture:
        Encoder: Conv layers that compress the image to a latent representation
        Decoder: Transposed conv layers that reconstruct the image
    
    Anomalies have high reconstruction error because the model only learned
    to reconstruct normal images.
    """
    
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        
        # Encoder: 224x224x3 → latent_dim
        self.encoder = nn.Sequential(
            # 224 → 112
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 112 → 56
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 56 → 28
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # 28 → 14
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 14 → 7
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            # Flatten and project to latent
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, latent_dim),
            nn.ReLU(inplace=True)
        )
        
        # Decoder: latent_dim → 224x224x3
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 512 * 7 * 7),
            nn.ReLU(inplace=True)
        )
        
        self.decoder_conv = nn.Sequential(
            # 7 → 14
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 14 → 28
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # 28 → 56
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 56 → 112
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 112 → 224
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()  # Output in [0, 1] range
        )
        
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input image to latent representation."""
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to reconstructed image."""
        x = self.decoder_fc(z)
        x = x.view(-1, 512, 7, 7)
        return self.decoder_conv(x)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: encode then decode."""
        z = self.encode(x)
        return self.decode(z)


def compute_reconstruction_error(
    model: nn.Module,
    image: torch.Tensor,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    Compute reconstruction error for anomaly scoring.
    
    Args:
        model: Trained autoencoder model.
        image: Input image tensor (B, C, H, W).
        reduction: 'mean' for single score, 'none' for per-pixel error map.
        
    Returns:
        Reconstruction error (anomaly score).
    """
    model.eval()
    with torch.no_grad():
        reconstructed = model(image)
        
        if reduction == 'none':
            # Per-pixel error for visualization
            error = torch.abs(image - reconstructed)
            return error
        else:
            # Mean squared error as anomaly score
            error = torch.mean((image - reconstructed) ** 2, dim=[1, 2, 3])
            return error


def create_autoencoder(latent_dim: int = 128) -> nn.Module:
    """
    Factory function to create an autoencoder model.
    
    Args:
        latent_dim: Dimension of the latent space.
        
    Returns:
        ConvAutoencoder model.
    """
    return ConvAutoencoder(latent_dim=latent_dim)

