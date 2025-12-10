"""
Batch inference script for processing multiple images.

Usage:
    python scripts/batch_inference.py --input_dir images/ --output results.csv
"""

import argparse
import csv
import json
import os
import sys
from glob import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from model import create_resnet18_classifier


def get_image_paths(input_dir):
    """Get all image paths from directory."""
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    paths = []
    for ext in extensions:
        paths.extend(glob(os.path.join(input_dir, '**', ext), recursive=True))
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description='Batch inference on images')
    parser.add_argument('--input_dir', type=str, required=True, help='Directory containing images')
    parser.add_argument('--output', type=str, default='results.csv', help='Output CSV file')
    parser.add_argument('--model', type=str, default='outputs/model.pth', help='Path to model')
    parser.add_argument('--encoder', type=str, default='outputs/label_encoder.json', help='Path to encoder')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load label encoder
    with open(args.encoder, 'r') as f:
        encoder_data = json.load(f)
    idx_to_label = {int(k): v for k, v in encoder_data['idx_to_label'].items()}
    
    # Load model
    model = create_resnet18_classifier(num_classes=len(idx_to_label), pretrained=False)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model = model.to(device)
    model.eval()
    
    # Transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Get image paths
    image_paths = get_image_paths(args.input_dir)
    print(f'Found {len(image_paths)} images')
    
    # Process images
    results = []
    
    with torch.no_grad():
        for path in tqdm(image_paths, desc='Processing'):
            try:
                image = Image.open(path).convert('RGB')
                input_tensor = transform(image).unsqueeze(0).to(device)
                
                outputs = model(input_tensor)
                probabilities = F.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                results.append({
                    'path': path,
                    'label': idx_to_label[predicted.item()],
                    'confidence': round(confidence.item(), 4)
                })
            except Exception as e:
                results.append({
                    'path': path,
                    'label': 'ERROR',
                    'confidence': 0.0
                })
                print(f'Error processing {path}: {e}')
    
    # Write results
    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'label', 'confidence'])
        writer.writeheader()
        writer.writerows(results)
    
    print(f'\nResults saved to {args.output}')
    
    # Summary
    defective_count = sum(1 for r in results if r['label'] == 'defective')
    normal_count = sum(1 for r in results if r['label'] == 'normal')
    print(f'\nSummary:')
    print(f'  Normal: {normal_count}')
    print(f'  Defective: {defective_count}')


if __name__ == '__main__':
    main()

