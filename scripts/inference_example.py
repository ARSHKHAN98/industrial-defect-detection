"""
Example script for running inference on a single image.

Usage:
    python scripts/inference_example.py --image test.jpg --model outputs/model.pth
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from model import create_resnet18_classifier


def main():
    parser = argparse.ArgumentParser(description='Run inference on a single image')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--model', type=str, default='outputs/model.pth', help='Path to model weights')
    parser.add_argument('--encoder', type=str, default='outputs/label_encoder.json', help='Path to label encoder')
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
    
    # Load and preprocess image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(args.image).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Run inference
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    label = idx_to_label[predicted.item()]
    conf = confidence.item()
    
    print(f'\nResult:')
    print(f'  Label: {label}')
    print(f'  Confidence: {conf:.4f}')
    
    # Print all class probabilities
    print(f'\nClass probabilities:')
    for idx, prob in enumerate(probabilities[0]):
        print(f'  {idx_to_label[idx]}: {prob.item():.4f}')


if __name__ == '__main__':
    main()

