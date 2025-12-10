"""
Grad-CAM implementation for visual explainability.

Shows WHERE the model is looking when making predictions.
Essential for production systems where operators need to understand decisions.
"""

from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    
    Produces heatmaps showing which regions of the image most influenced
    the model's prediction.
    """
    
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        Args:
            model: The classification model.
            target_layer: The convolutional layer to visualize (usually the last conv layer).
        """
        self.model = model
        self.target_layer = target_layer
        
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
        
    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
            
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
            
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
        
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for the input.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W).
            target_class: Class to visualize. If None, uses predicted class.
            
        Returns:
            Heatmap as numpy array (H, W) normalized to [0, 1].
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
            
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Compute weights (global average pooling of gradients)
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        
        # Weighted combination of activation maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()
        
        # Normalize to [0, 1]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam


def get_gradcam_for_resnet(model: nn.Module) -> GradCAM:
    """
    Create GradCAM for a ResNet model.
    
    Uses the last convolutional layer (layer4) as the target.
    """
    # ResNet's last conv layer before avg pool
    target_layer = model.layer4[-1].conv2
    return GradCAM(model, target_layer)


def apply_heatmap_to_image(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: str = 'jet'
) -> np.ndarray:
    """
    Overlay heatmap on original image.
    
    Args:
        image: Original image as numpy array (H, W, 3) in [0, 255].
        heatmap: Heatmap as numpy array (H, W) in [0, 1].
        alpha: Blending factor for heatmap.
        colormap: Matplotlib colormap name.
        
    Returns:
        Blended image as numpy array (H, W, 3) in [0, 255].
    """
    import matplotlib.pyplot as plt
    
    # Resize heatmap to match image size
    heatmap_resized = np.array(
        Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
            (image.shape[1], image.shape[0]),
            Image.BILINEAR
        )
    ) / 255.0
    
    # Apply colormap
    cmap = plt.get_cmap(colormap)
    heatmap_colored = cmap(heatmap_resized)[:, :, :3]  # Remove alpha channel
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    
    # Blend with original image
    blended = (alpha * heatmap_colored + (1 - alpha) * image).astype(np.uint8)
    
    return blended


def generate_explanation(
    model: nn.Module,
    image_path: str,
    device: torch.device,
    target_class: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """
    Generate visual explanation for a prediction.
    
    Args:
        model: Trained classification model.
        image_path: Path to input image.
        device: Torch device.
        target_class: Class to explain (None for predicted class).
        
    Returns:
        Tuple of (original_image, heatmap_overlay, predicted_class, confidence).
    """
    # Load and preprocess image
    original_image = Image.open(image_path).convert('RGB')
    original_np = np.array(original_image.resize((224, 224)))
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(original_image).unsqueeze(0).to(device)
    
    # Get prediction
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    predicted_class = predicted.item()
    confidence_score = confidence.item()
    
    # Generate Grad-CAM
    gradcam = get_gradcam_for_resnet(model)
    heatmap = gradcam.generate(input_tensor, target_class or predicted_class)
    
    # Create overlay
    overlay = apply_heatmap_to_image(original_np, heatmap)
    
    return original_np, overlay, predicted_class, confidence_score


def save_explanation(
    original: np.ndarray,
    overlay: np.ndarray,
    output_path: str
):
    """
    Save side-by-side comparison of original and explained image.
    """
    # Combine side by side
    combined = np.concatenate([original, overlay], axis=1)
    Image.fromarray(combined).save(output_path)


if __name__ == '__main__':
    # Example usage
    import argparse
    import json
    from model import create_resnet18_classifier
    
    parser = argparse.ArgumentParser(description='Generate visual explanation')
    parser.add_argument('--image', type=str, required=True, help='Input image path')
    parser.add_argument('--model_path', type=str, default='outputs/model.pth')
    parser.add_argument('--encoder_path', type=str, default='outputs/label_encoder.json')
    parser.add_argument('--output', type=str, default='explanation.png')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load label encoder
    with open(args.encoder_path, 'r') as f:
        encoder_data = json.load(f)
    idx_to_label = {int(k): v for k, v in encoder_data['idx_to_label'].items()}
    
    # Load model
    model = create_resnet18_classifier(num_classes=len(idx_to_label), pretrained=False)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    
    # Generate explanation
    original, overlay, pred_class, conf = generate_explanation(model, args.image, device)
    
    print(f'Prediction: {idx_to_label[pred_class]} (confidence: {conf:.4f})')
    
    save_explanation(original, overlay, args.output)
    print(f'Explanation saved to {args.output}')

