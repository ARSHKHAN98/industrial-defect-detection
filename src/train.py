"""
Training script for industrial defect detection model.

Usage:
    python src/train.py --manifest data/manifest.csv --image_root data/images --output_dir outputs
"""

import argparse
import json
import os
from typing import Dict, Tuple

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from dataset import DefectDataset, get_default_transforms
from model import create_resnet18_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train defect detection model')
    parser.add_argument('--manifest', type=str, required=True,
                        help='Path to CSV manifest file')
    parser.add_argument('--image_root', type=str, required=True,
                        help='Root directory containing images')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save model and label encoder')
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    return parser.parse_args()


def create_label_encoder(labels: pd.Series) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Creates label encoder mappings from unique labels.
    
    Args:
        labels: Series of label strings.
        
    Returns:
        Tuple of (label_to_idx, idx_to_label) dictionaries.
    """
    unique_labels = sorted(labels.unique())
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    return label_to_idx, idx_to_label


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> float:
    """
    Trains the model for one epoch.
    
    Returns:
        Average loss for the epoch.
    """
    model.train()
    total_loss = 0.0
    
    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(dataloader)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> Tuple[list, list]:
    """
    Evaluates the model on validation data.
    
    Returns:
        Tuple of (all_predictions, all_labels).
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    return all_preds, all_labels


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load manifest
    print(f'Loading manifest from {args.manifest}')
    df = pd.read_csv(args.manifest)
    print(f'Total samples: {len(df)}')
    
    # Create label encoder
    label_to_idx, idx_to_label = create_label_encoder(df['label'])
    num_classes = len(label_to_idx)
    print(f'Classes: {label_to_idx}')
    
    # Split data
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    print(f'Train samples: {len(train_df)}, Val samples: {len(val_df)}')
    
    # Create datasets
    transform = get_default_transforms()
    train_dataset = DefectDataset(train_df, args.image_root, label_to_idx, transform)
    val_dataset = DefectDataset(val_df, args.image_root, label_to_idx, transform)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    # Create model
    print('Loading pretrained ResNet18...')
    model = create_resnet18_classifier(num_classes=num_classes, pretrained=True)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Training loop
    print(f'\nStarting training for {args.epochs} epochs...')
    best_acc = 0.0
    
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_preds, val_labels = evaluate(model, val_loader, device)
        val_acc = accuracy_score(val_labels, val_preds)
        
        print(f'Epoch {epoch + 1}/{args.epochs} - Loss: {train_loss:.4f} - Val Acc: {val_acc:.4f}')
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'model.pth'))
    
    # Final evaluation
    print('\n' + '=' * 50)
    print('Final Evaluation on Validation Set')
    print('=' * 50)
    
    # Load best model
    model.load_state_dict(torch.load(os.path.join(args.output_dir, 'model.pth')))
    val_preds, val_labels = evaluate(model, val_loader, device)
    
    # Convert indices to labels for report
    val_preds_labels = [idx_to_label[p] for p in val_preds]
    val_true_labels = [idx_to_label[l] for l in val_labels]
    
    print(f'\nAccuracy: {accuracy_score(val_true_labels, val_preds_labels):.4f}')
    print('\nClassification Report:')
    print(classification_report(val_true_labels, val_preds_labels))
    
    # Save label encoder
    encoder_path = os.path.join(args.output_dir, 'label_encoder.json')
    with open(encoder_path, 'w') as f:
        json.dump({
            'label_to_idx': label_to_idx,
            'idx_to_label': {str(k): v for k, v in idx_to_label.items()}
        }, f, indent=2)
    
    print(f'\nModel saved to {os.path.join(args.output_dir, "model.pth")}')
    print(f'Label encoder saved to {encoder_path}')


if __name__ == '__main__':
    main()

