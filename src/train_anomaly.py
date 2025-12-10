"""
Training script for unsupervised anomaly detection.

Train ONLY on normal images. The model learns to reconstruct normal patterns.
Anomalies are detected by high reconstruction error at inference time.

Usage:
    python src/train_anomaly.py \
        --image_dir data/normal_images \
        --output_dir outputs/anomaly \
        --epochs 50
"""

import argparse
import json
import os
from glob import glob
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import numpy as np

from anomaly_model import create_autoencoder, compute_reconstruction_error


class NormalImageDataset(Dataset):
    """
    Dataset for loading normal images (no labels needed).
    """
    
    def __init__(self, image_paths: List[str], transform=None):
        self.image_paths = image_paths
        self.transform = transform or self._default_transform()
        
    def _default_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            # No ImageNet normalization - we want [0,1] for reconstruction
        ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image


def parse_args():
    parser = argparse.ArgumentParser(description='Train anomaly detection model')
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Directory containing ONLY normal images')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save model and threshold')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--latent_dim', type=int, default=128,
                        help='Latent space dimension')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--threshold_percentile', type=float, default=95,
                        help='Percentile for anomaly threshold (on training data)')
    return parser.parse_args()


def get_image_paths(image_dir: str) -> List[str]:
    """Collect all image paths from directory."""
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    paths = []
    for ext in extensions:
        paths.extend(glob(os.path.join(image_dir, '**', ext), recursive=True))
    return sorted(paths)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    for images in dataloader:
        images = images.to(device)
        
        optimizer.zero_grad()
        reconstructed = model(images)
        loss = criterion(reconstructed, images)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(dataloader)


def compute_threshold(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    percentile: float = 95
) -> float:
    """
    Compute anomaly threshold based on reconstruction errors of normal images.
    
    Anything above this threshold is considered anomalous.
    """
    model.eval()
    all_errors = []
    
    with torch.no_grad():
        for images in dataloader:
            images = images.to(device)
            errors = compute_reconstruction_error(model, images, reduction='mean')
            all_errors.extend(errors.cpu().numpy())
    
    threshold = np.percentile(all_errors, percentile)
    return float(threshold)


def main():
    args = parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load image paths
    image_paths = get_image_paths(args.image_dir)
    print(f'Found {len(image_paths)} normal images')
    
    if len(image_paths) < 10:
        raise ValueError('Need at least 10 images for training')
    
    # Create dataset and split
    dataset = NormalImageDataset(image_paths)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    print(f'Train: {len(train_dataset)}, Val: {len(val_dataset)}')
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    # Create model
    model = create_autoencoder(latent_dim=args.latent_dim)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Training loop
    print(f'\nTraining for {args.epochs} epochs...')
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images in val_loader:
                images = images.to(device)
                reconstructed = model(images)
                val_loss += criterion(reconstructed, images).item()
        val_loss /= len(val_loader)
        
        scheduler.step(val_loss)
        
        print(f'Epoch {epoch + 1}/{args.epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'anomaly_model.pth'))
    
    # Load best model and compute threshold
    print('\nComputing anomaly threshold...')
    model.load_state_dict(torch.load(os.path.join(args.output_dir, 'anomaly_model.pth')))
    
    threshold = compute_threshold(model, train_loader, device, args.threshold_percentile)
    print(f'Anomaly threshold (p{args.threshold_percentile}): {threshold:.6f}')
    
    # Save config
    config = {
        'latent_dim': args.latent_dim,
        'threshold': threshold,
        'threshold_percentile': args.threshold_percentile,
        'train_images': len(train_dataset),
        'best_val_loss': best_val_loss
    }
    
    with open(os.path.join(args.output_dir, 'anomaly_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f'\nModel saved to {os.path.join(args.output_dir, "anomaly_model.pth")}')
    print(f'Config saved to {os.path.join(args.output_dir, "anomaly_config.json")}')
    print('\nUsage: Images with reconstruction error > threshold are anomalous')


if __name__ == '__main__':
    main()

