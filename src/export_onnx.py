"""
Export trained models to ONNX format for edge deployment.

ONNX models can run on:
- NVIDIA Jetson (TensorRT)
- Intel OpenVINO
- ONNX Runtime (CPU/GPU)
- Mobile devices (CoreML, TFLite via conversion)

Usage:
    python src/export_onnx.py --model_path outputs/model.pth --output outputs/model.onnx
"""

import argparse
import json
import os

import torch

from model import create_resnet18_classifier
from anomaly_model import create_autoencoder


def export_classifier_to_onnx(
    model_path: str,
    encoder_path: str,
    output_path: str,
    opset_version: int = 11
):
    """
    Export classification model to ONNX format.
    
    Args:
        model_path: Path to saved PyTorch model weights.
        encoder_path: Path to label encoder JSON.
        output_path: Output path for ONNX model.
        opset_version: ONNX opset version.
    """
    # Load label encoder to get num_classes
    with open(encoder_path, 'r') as f:
        encoder_data = json.load(f)
    num_classes = len(encoder_data['idx_to_label'])
    
    # Create and load model
    model = create_resnet18_classifier(num_classes=num_classes, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 224, 224)
    
    # Export
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['image'],
        output_names=['logits'],
        dynamic_axes={
            'image': {0: 'batch_size'},
            'logits': {0: 'batch_size'}
        }
    )
    
    print(f'Classifier exported to {output_path}')
    print(f'Input shape: (batch, 3, 224, 224)')
    print(f'Output shape: (batch, {num_classes})')


def export_autoencoder_to_onnx(
    model_path: str,
    config_path: str,
    output_path: str,
    opset_version: int = 11
):
    """
    Export autoencoder model to ONNX format.
    """
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Create and load model
    model = create_autoencoder(latent_dim=config['latent_dim'])
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 224, 224)
    
    # Export
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['image'],
        output_names=['reconstructed'],
        dynamic_axes={
            'image': {0: 'batch_size'},
            'reconstructed': {0: 'batch_size'}
        }
    )
    
    print(f'Autoencoder exported to {output_path}')
    print(f'Input shape: (batch, 3, 224, 224)')
    print(f'Output shape: (batch, 3, 224, 224)')
    print(f'Anomaly threshold: {config["threshold"]:.6f}')


def verify_onnx_model(onnx_path: str):
    """Verify the exported ONNX model."""
    try:
        import onnx
        import onnxruntime as ort
        
        # Load and check model
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        print(f'✓ ONNX model structure is valid')
        
        # Test inference with ONNX Runtime
        session = ort.InferenceSession(onnx_path)
        input_name = session.get_inputs()[0].name
        dummy_input = torch.randn(1, 3, 224, 224).numpy()
        
        outputs = session.run(None, {input_name: dummy_input})
        print(f'✓ ONNX Runtime inference successful')
        print(f'  Output shape: {outputs[0].shape}')
        
    except ImportError:
        print('Install onnx and onnxruntime to verify: pip install onnx onnxruntime')


def main():
    parser = argparse.ArgumentParser(description='Export model to ONNX')
    parser.add_argument('--model_type', type=str, choices=['classifier', 'autoencoder'],
                        default='classifier', help='Type of model to export')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to saved model weights')
    parser.add_argument('--config_path', type=str,
                        help='Path to encoder JSON (classifier) or config JSON (autoencoder)')
    parser.add_argument('--output', type=str, required=True,
                        help='Output path for ONNX model')
    parser.add_argument('--verify', action='store_true',
                        help='Verify exported model with ONNX Runtime')
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    
    if args.model_type == 'classifier':
        config_path = args.config_path or 'outputs/label_encoder.json'
        export_classifier_to_onnx(args.model_path, config_path, args.output)
    else:
        config_path = args.config_path or 'outputs/anomaly/anomaly_config.json'
        export_autoencoder_to_onnx(args.model_path, config_path, args.output)
    
    if args.verify:
        print('\nVerifying exported model...')
        verify_onnx_model(args.output)


if __name__ == '__main__':
    main()

