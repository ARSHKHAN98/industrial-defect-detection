"""
FastAPI inference server for industrial defect detection.

Features:
- Binary classification (normal/defective)
- Anomaly detection (reconstruction-based)
- Visual explanations with Grad-CAM

Usage:
    uvicorn api.app:app --host 0.0.0.0 --port 8000
"""

import base64
import json
import os
from io import BytesIO
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from torchvision import transforms

# Add parent directory to path for imports
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model import create_resnet18_classifier
from anomaly_model import create_autoencoder, compute_reconstruction_error
from explainability import GradCAM, get_gradcam_for_resnet, apply_heatmap_to_image


# Configuration
MODEL_PATH = os.environ.get('MODEL_PATH', 'outputs/model.pth')
ENCODER_PATH = os.environ.get('ENCODER_PATH', 'outputs/label_encoder.json')
ANOMALY_MODEL_PATH = os.environ.get('ANOMALY_MODEL_PATH', 'outputs/anomaly/anomaly_model.pth')
ANOMALY_CONFIG_PATH = os.environ.get('ANOMALY_CONFIG_PATH', 'outputs/anomaly/anomaly_config.json')

# Global models (lazy loaded)
_classifier_model: Optional[torch.nn.Module] = None
_anomaly_model: Optional[torch.nn.Module] = None
_idx_to_label: Optional[dict] = None
_anomaly_threshold: Optional[float] = None
_device: Optional[torch.device] = None


def get_classifier_transform() -> transforms.Compose:
    """Returns the image transform pipeline for classifier."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_anomaly_transform() -> transforms.Compose:
    """Returns the image transform pipeline for anomaly detection."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])


def load_classifier():
    """Loads classifier model and label encoder."""
    global _classifier_model, _idx_to_label, _device
    
    if _classifier_model is not None:
        return
    
    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not os.path.exists(ENCODER_PATH):
        raise RuntimeError(f'Label encoder not found at {ENCODER_PATH}')
        
    with open(ENCODER_PATH, 'r') as f:
        encoder_data = json.load(f)
    _idx_to_label = {int(k): v for k, v in encoder_data['idx_to_label'].items()}
    num_classes = len(_idx_to_label)
    
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f'Model not found at {MODEL_PATH}')
    
    _classifier_model = create_resnet18_classifier(num_classes=num_classes, pretrained=False)
    _classifier_model.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
    _classifier_model = _classifier_model.to(_device)
    _classifier_model.eval()
    
    print(f'Classifier loaded from {MODEL_PATH}')


def load_anomaly_model():
    """Loads anomaly detection model."""
    global _anomaly_model, _anomaly_threshold, _device
    
    if _anomaly_model is not None:
        return
    
    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not os.path.exists(ANOMALY_CONFIG_PATH):
        raise RuntimeError(f'Anomaly config not found at {ANOMALY_CONFIG_PATH}')
    
    with open(ANOMALY_CONFIG_PATH, 'r') as f:
        config = json.load(f)
    
    _anomaly_threshold = config['threshold']
    latent_dim = config['latent_dim']
    
    if not os.path.exists(ANOMALY_MODEL_PATH):
        raise RuntimeError(f'Anomaly model not found at {ANOMALY_MODEL_PATH}')
    
    _anomaly_model = create_autoencoder(latent_dim=latent_dim)
    _anomaly_model.load_state_dict(torch.load(ANOMALY_MODEL_PATH, map_location=_device))
    _anomaly_model = _anomaly_model.to(_device)
    _anomaly_model.eval()
    
    print(f'Anomaly model loaded from {ANOMALY_MODEL_PATH}')


# FastAPI app
app = FastAPI(
    title='Industrial Defect Detector API',
    description='API for detecting surface defects with explainability and anomaly detection',
    version='2.0.0'
)


@app.on_event('startup')
async def startup_event():
    """Load models on startup."""
    try:
        load_classifier()
    except RuntimeError as e:
        print(f'Warning: Could not load classifier: {e}')
    
    try:
        load_anomaly_model()
    except RuntimeError as e:
        print(f'Warning: Could not load anomaly model: {e}')


@app.get('/')
async def root():
    """Health check endpoint."""
    return {
        'status': 'healthy',
        'classifier_loaded': _classifier_model is not None,
        'anomaly_model_loaded': _anomaly_model is not None
    }


@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    """
    Predict defect status using supervised classifier.
    
    Returns:
        JSON with predicted label and confidence.
    """
    if _classifier_model is None:
        try:
            load_classifier()
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
    
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail='File must be an image')
    
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert('RGB')
        
        transform = get_classifier_transform()
        input_tensor = transform(image).unsqueeze(0).to(_device)
        
        with torch.no_grad():
            outputs = _classifier_model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        return {
            'label': _idx_to_label[predicted_idx.item()],
            'confidence': round(confidence.item(), 4)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Prediction failed: {str(e)}')


@app.post('/predict/explain')
async def predict_with_explanation(file: UploadFile = File(...)):
    """
    Predict with Grad-CAM visual explanation.
    
    Returns:
        JSON with label, confidence, and base64-encoded heatmap image.
    """
    if _classifier_model is None:
        try:
            load_classifier()
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
    
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail='File must be an image')
    
    try:
        contents = await file.read()
        original_image = Image.open(BytesIO(contents)).convert('RGB')
        original_resized = original_image.resize((224, 224))
        original_np = np.array(original_resized)
        
        transform = get_classifier_transform()
        input_tensor = transform(original_image).unsqueeze(0).to(_device)
        
        # Get prediction
        with torch.no_grad():
            outputs = _classifier_model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        predicted_label = _idx_to_label[predicted_idx.item()]
        
        # Generate Grad-CAM
        gradcam = get_gradcam_for_resnet(_classifier_model)
        heatmap = gradcam.generate(input_tensor, predicted_idx.item())
        
        # Create overlay
        overlay = apply_heatmap_to_image(original_np, heatmap)
        
        # Encode overlay as base64
        overlay_pil = Image.fromarray(overlay)
        buffer = BytesIO()
        overlay_pil.save(buffer, format='PNG')
        heatmap_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return {
            'label': predicted_label,
            'confidence': round(confidence.item(), 4),
            'explanation_image': f'data:image/png;base64,{heatmap_base64}'
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Prediction failed: {str(e)}')


@app.post('/anomaly')
async def detect_anomaly(file: UploadFile = File(...)):
    """
    Detect anomalies using unsupervised autoencoder.
    
    No labeled defects needed - flags anything that doesn't look "normal".
    
    Returns:
        JSON with anomaly status, reconstruction error, and threshold.
    """
    if _anomaly_model is None:
        try:
            load_anomaly_model()
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
    
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail='File must be an image')
    
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert('RGB')
        
        transform = get_anomaly_transform()
        input_tensor = transform(image).unsqueeze(0).to(_device)
        
        # Compute reconstruction error
        error = compute_reconstruction_error(_anomaly_model, input_tensor, reduction='mean')
        error_value = error.item()
        
        is_anomaly = error_value > _anomaly_threshold
        
        return {
            'is_anomaly': is_anomaly,
            'reconstruction_error': round(error_value, 6),
            'threshold': round(_anomaly_threshold, 6),
            'status': 'anomaly_detected' if is_anomaly else 'normal'
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Anomaly detection failed: {str(e)}')


@app.post('/anomaly/visualize')
async def visualize_anomaly(file: UploadFile = File(...)):
    """
    Visualize reconstruction error as a heatmap.
    
    Shows WHERE the anomalies are detected (high reconstruction error regions).
    
    Returns:
        JSON with anomaly status and base64-encoded error heatmap.
    """
    if _anomaly_model is None:
        try:
            load_anomaly_model()
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
    
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail='File must be an image')
    
    try:
        contents = await file.read()
        original_image = Image.open(BytesIO(contents)).convert('RGB')
        original_resized = original_image.resize((224, 224))
        original_np = np.array(original_resized)
        
        transform = get_anomaly_transform()
        input_tensor = transform(original_image).unsqueeze(0).to(_device)
        
        # Compute per-pixel error
        error_map = compute_reconstruction_error(_anomaly_model, input_tensor, reduction='none')
        error_map = error_map.squeeze().cpu().numpy()
        
        # Average across channels and normalize
        error_heatmap = np.mean(error_map, axis=0)
        error_heatmap = (error_heatmap - error_heatmap.min()) / (error_heatmap.max() - error_heatmap.min() + 1e-8)
        
        # Create overlay
        overlay = apply_heatmap_to_image(original_np, error_heatmap, alpha=0.6)
        
        # Compute overall score
        overall_error = np.mean(error_map ** 2)
        is_anomaly = overall_error > _anomaly_threshold
        
        # Encode as base64
        overlay_pil = Image.fromarray(overlay)
        buffer = BytesIO()
        overlay_pil.save(buffer, format='PNG')
        heatmap_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return {
            'is_anomaly': is_anomaly,
            'reconstruction_error': round(float(overall_error), 6),
            'threshold': round(_anomaly_threshold, 6),
            'error_heatmap': f'data:image/png;base64,{heatmap_base64}'
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Visualization failed: {str(e)}')
