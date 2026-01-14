"""
Evaluate anomaly detection model with AUROC and other metrics.

Usage:
    python scripts/evaluate_anomaly.py \
        --test_dir data/mvtec/bottle/test \
        --model outputs/anomaly/anomaly_model.pth \
        --config outputs/anomaly/anomaly_config.json
"""

import argparse
import json
import os
import sys
from glob import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score, roc_curve
from tqdm import tqdm

from anomaly_model import create_autoencoder, compute_reconstruction_error


def get_test_samples(test_dir):
    """
    Get test samples from MVTec-style directory structure.
    
    Expected structure:
        test_dir/
        ├── good/
        │   ├── 000.png
        │   └── ...
        └── defect_type/
            ├── 000.png
            └── ...
    """
    samples = []
    
    for subdir in os.listdir(test_dir):
        subdir_path = os.path.join(test_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue
            
        is_anomaly = subdir != 'good'
        
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp']:
            for img_path in glob(os.path.join(subdir_path, ext)):
                samples.append({
                    'path': img_path,
                    'is_anomaly': is_anomaly,
                    'defect_type': subdir if is_anomaly else None
                })
    
    return samples


def main():
    parser = argparse.ArgumentParser(description='Evaluate anomaly detection model')
    parser.add_argument('--test_dir', type=str, required=True,
                        help='Directory containing test images (MVTec structure)')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to anomaly model weights')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to anomaly config JSON')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load config
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    threshold = config['threshold']
    latent_dim = config['latent_dim']
    
    # Load model
    model = create_autoencoder(latent_dim=latent_dim)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model = model.to(device)
    model.eval()
    
    # Transform (no normalization for autoencoder)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    # Get test samples
    samples = get_test_samples(args.test_dir)
    print(f'Found {len(samples)} test samples')
    
    normal_count = sum(1 for s in samples if not s['is_anomaly'])
    anomaly_count = len(samples) - normal_count
    print(f'Normal: {normal_count}, Anomalous: {anomaly_count}')
    
    # Compute reconstruction errors
    all_errors = []
    all_labels = []
    
    with torch.no_grad():
        for sample in tqdm(samples, desc='Evaluating'):
            image = Image.open(sample['path']).convert('RGB')
            input_tensor = transform(image).unsqueeze(0).to(device)
            
            error = compute_reconstruction_error(model, input_tensor, reduction='mean')
            
            all_errors.append(error.item())
            all_labels.append(1 if sample['is_anomaly'] else 0)
    
    all_errors = np.array(all_errors)
    all_labels = np.array(all_labels)
    
    # Compute metrics
    print('\n' + '=' * 60)
    print('ANOMALY DETECTION EVALUATION RESULTS')
    print('=' * 60)
    
    # AUROC
    auroc = roc_auc_score(all_labels, all_errors)
    print(f'\nAUROC: {auroc:.4f} ({auroc*100:.2f}%)')
    
    # Find optimal threshold using F1
    precision, recall, thresholds_pr = precision_recall_curve(all_labels, all_errors)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds_pr[optimal_idx] if optimal_idx < len(thresholds_pr) else threshold
    optimal_f1 = f1_scores[optimal_idx]
    
    print(f'Optimal F1-Score: {optimal_f1:.4f} (at threshold {optimal_threshold:.6f})')
    
    # Precision at 90% recall
    recall_90_idx = np.argmin(np.abs(recall - 0.90))
    precision_at_90_recall = precision[recall_90_idx]
    print(f'Precision@90%Recall: {precision_at_90_recall:.4f}')
    
    # Using trained threshold
    predictions = (all_errors > threshold).astype(int)
    
    tp = np.sum((predictions == 1) & (all_labels == 1))
    fp = np.sum((predictions == 1) & (all_labels == 0))
    tn = np.sum((predictions == 0) & (all_labels == 0))
    fn = np.sum((predictions == 0) & (all_labels == 1))
    
    accuracy = (tp + tn) / len(all_labels)
    precision_val = tp / (tp + fp + 1e-8)
    recall_val = tp / (tp + fn + 1e-8)
    f1_val = 2 * (precision_val * recall_val) / (precision_val + recall_val + 1e-8)
    
    print(f'\nUsing trained threshold ({threshold:.6f}):')
    print(f'  Accuracy: {accuracy:.4f}')
    print(f'  Precision: {precision_val:.4f}')
    print(f'  Recall: {recall_val:.4f}')
    print(f'  F1-Score: {f1_val:.4f}')
    
    print(f'\nConfusion Matrix:')
    print(f'                 Predicted')
    print(f'              Normal  Anomaly')
    print(f'Actual Normal   {tn:5d}   {fp:5d}')
    print(f'Actual Anomaly  {fn:5d}   {tp:5d}')
    
    # Error statistics
    print(f'\nReconstruction Error Statistics:')
    print(f'  Normal samples: mean={np.mean(all_errors[all_labels==0]):.6f}, std={np.std(all_errors[all_labels==0]):.6f}')
    print(f'  Anomaly samples: mean={np.mean(all_errors[all_labels==1]):.6f}, std={np.std(all_errors[all_labels==1]):.6f}')


if __name__ == '__main__':
    main()





