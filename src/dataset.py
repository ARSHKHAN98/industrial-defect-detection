"""
PyTorch Dataset class for loading industrial defect images from a CSV manifest.
"""

import os
from typing import Callable, Optional, Tuple

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def get_default_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Returns default transforms for ResNet input.
    
    Args:
        image_size: Target size for resizing images.
        
    Returns:
        Composed transforms for preprocessing.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


class DefectDataset(Dataset):
    """
    Dataset for loading industrial surface images with defect labels.
    
    Expects a CSV manifest with columns: 'path', 'label'
    """
    
    def __init__(
        self,
        manifest_df: pd.DataFrame,
        image_root: str,
        label_to_idx: dict,
        transform: Optional[Callable] = None
    ):
        """
        Args:
            manifest_df: DataFrame with 'path' and 'label' columns.
            image_root: Root directory containing the images.
            label_to_idx: Mapping from label strings to integer indices.
            transform: Optional transform to apply to images.
        """
        self.manifest = manifest_df.reset_index(drop=True)
        self.image_root = image_root
        self.label_to_idx = label_to_idx
        self.transform = transform or get_default_transforms()
        
    def __len__(self) -> int:
        return len(self.manifest)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.manifest.iloc[idx]
        image_path = os.path.join(self.image_root, row['path'])
        label = self.label_to_idx[row['label']]
        
        # Load and convert to RGB
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

