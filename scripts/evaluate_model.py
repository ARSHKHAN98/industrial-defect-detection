"""
Evaluate a trained model on a test dataset.

Usage:
    python scripts/evaluate_model.py --manifest data/test.csv --image_root data/images
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np

from dataset import DefectDataset, get_default_transforms
from model import create_resnet18_classifier


def main():
    parser = argparse.ArgumentParser(description='Evaluate model on test set')
    parser.add_argument('--manifest', type=str, required=True, help='Path to test CSV')
    parser.add_argument('--image_root', type=str, required=True, help='Image root directory')
    parser.add_argument('--model', type=str, default='outputs/model.pth', help='Path to model')
    parser.add_argument('--encoder', type=str, default='outputs/label_encoder.json', help='Path to encoder')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load label encoder
    with open(args.encoder, 'r') as f:
        encoder_data = json.load(f)
    label_to_idx = encoder_data['label_to_idx']
    idx_to_label = {int(k): v for k, v in encoder_data['idx_to_label'].items()}
    
    # Load test data
    df = pd.read_csv(args.manifest)
    print(f'Test samples: {len(df)}')
    
    # Create dataset
    transform = get_default_transforms()
    test_dataset = DefectDataset(df, args.image_root, label_to_idx, transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    # Load model
    model = create_resnet18_classifier(num_classes=len(label_to_idx), pretrained=False)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model = model.to(device)
    model.eval()
    
    # Evaluate
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Convert to label names
    pred_labels = [idx_to_label[p] for p in all_preds]
    true_labels = [idx_to_label[l] for l in all_labels]
    
    # Metrics
    print('\n' + '=' * 50)
    print('EVALUATION RESULTS')
    print('=' * 50)
    
    print(f'\nAccuracy: {accuracy_score(true_labels, pred_labels):.4f}')
    
    print('\nClassification Report:')
    print(classification_report(true_labels, pred_labels))
    
    print('Confusion Matrix:')
    labels = sorted(set(true_labels))
    cm = confusion_matrix(true_labels, pred_labels, labels=labels)
    
    # Pretty print confusion matrix
    print(f'{"":>12}', end='')
    for l in labels:
        print(f'{l:>12}', end='')
    print()
    
    for i, row in enumerate(cm):
        print(f'{labels[i]:>12}', end='')
        for val in row:
            print(f'{val:>12}', end='')
        print()


if __name__ == '__main__':
    main()

