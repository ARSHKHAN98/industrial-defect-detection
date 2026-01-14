"""
Prepare MVTec AD dataset for training.

Converts MVTec directory structure to our format.

Usage:
    python scripts/prepare_mvtec.py \
        --mvtec_root /path/to/mvtec_anomaly_detection \
        --output_dir data/mvtec \
        --category bottle
"""

import argparse
import os
import csv
from glob import glob
from shutil import copy2


MVTEC_CATEGORIES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]


def prepare_category(mvtec_root, output_dir, category):
    """Prepare a single MVTec category."""
    
    cat_root = os.path.join(mvtec_root, category)
    cat_output = os.path.join(output_dir, category)
    
    if not os.path.exists(cat_root):
        raise ValueError(f'Category not found: {cat_root}')
    
    os.makedirs(cat_output, exist_ok=True)
    
    # Training data (only "good" images for anomaly detection)
    train_good_dir = os.path.join(cat_root, 'train', 'good')
    
    if os.path.exists(train_good_dir):
        train_output = os.path.join(cat_output, 'train', 'good')
        os.makedirs(train_output, exist_ok=True)
        
        # Create symlink instead of copying
        for img in glob(os.path.join(train_good_dir, '*.png')):
            dst = os.path.join(train_output, os.path.basename(img))
            if not os.path.exists(dst):
                os.symlink(img, dst)
        
        train_count = len(glob(os.path.join(train_output, '*.png')))
        print(f'Training (good): {train_count} images')
    
    # Test data (good + defect types)
    test_root = os.path.join(cat_root, 'test')
    test_output = os.path.join(cat_output, 'test')
    
    if os.path.exists(test_root):
        test_samples = []
        
        for subdir in os.listdir(test_root):
            subdir_path = os.path.join(test_root, subdir)
            if not os.path.isdir(subdir_path):
                continue
            
            out_subdir = os.path.join(test_output, subdir)
            os.makedirs(out_subdir, exist_ok=True)
            
            is_good = subdir == 'good'
            
            for img in glob(os.path.join(subdir_path, '*.png')):
                dst = os.path.join(out_subdir, os.path.basename(img))
                if not os.path.exists(dst):
                    os.symlink(img, dst)
                
                test_samples.append({
                    'path': os.path.relpath(dst, cat_output),
                    'label': 'normal' if is_good else 'defective',
                    'defect_type': None if is_good else subdir
                })
        
        # Write test manifest
        manifest_path = os.path.join(cat_output, 'test_manifest.csv')
        with open(manifest_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['path', 'label', 'defect_type'])
            writer.writeheader()
            writer.writerows(test_samples)
        
        normal_count = sum(1 for s in test_samples if s['label'] == 'normal')
        defect_count = len(test_samples) - normal_count
        print(f'Test: {normal_count} normal, {defect_count} defective')
        print(f'Manifest: {manifest_path}')
    
    return cat_output


def main():
    parser = argparse.ArgumentParser(description='Prepare MVTec AD dataset')
    parser.add_argument('--mvtec_root', type=str, required=True,
                        help='Path to MVTec AD root directory')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory')
    parser.add_argument('--category', type=str, default='all',
                        help=f'Category to prepare (or "all"). Options: {MVTEC_CATEGORIES}')
    args = parser.parse_args()
    
    if args.category == 'all':
        categories = MVTEC_CATEGORIES
    else:
        if args.category not in MVTEC_CATEGORIES:
            raise ValueError(f'Unknown category: {args.category}. Options: {MVTEC_CATEGORIES}')
        categories = [args.category]
    
    for cat in categories:
        print(f'\n{"="*50}')
        print(f'Preparing: {cat}')
        print("="*50)
        try:
            prepare_category(args.mvtec_root, args.output_dir, cat)
        except Exception as e:
            print(f'Error: {e}')
    
    print(f'\nDone! Data prepared in {args.output_dir}')
    print('\nFor anomaly detection training:')
    print(f'  python src/train_anomaly.py --image_dir {args.output_dir}/<category>/train/good')
    print('\nFor evaluation:')
    print(f'  python scripts/evaluate_anomaly.py --test_dir {args.output_dir}/<category>/test')


if __name__ == '__main__':
    main()





