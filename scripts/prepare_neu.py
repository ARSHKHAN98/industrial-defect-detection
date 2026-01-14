"""
Prepare NEU Surface Defect Database for training.

Downloads and converts to our CSV manifest format.

Usage:
    python scripts/prepare_neu.py --neu_root /path/to/NEU --output data/neu
"""

import argparse
import os
import csv
from glob import glob
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser(description='Prepare NEU dataset')
    parser.add_argument('--neu_root', type=str, required=True,
                        help='Path to NEU dataset root directory')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for manifests')
    parser.add_argument('--test_split', type=float, default=0.2,
                        help='Fraction for test set')
    parser.add_argument('--binary', action='store_true',
                        help='Convert to binary (normal vs defective) instead of 6-class')
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    
    # NEU dataset has 6 defect classes, no "normal" class by default
    # All images are defective with different defect types
    defect_classes = [
        'Cr',  # Crazing
        'In',  # Inclusion
        'Pa',  # Patches
        'PS',  # Pitted Surface
        'RS',  # Rolled-in Scale
        'Sc'   # Scratches
    ]
    
    class_names = {
        'Cr': 'crazing',
        'In': 'inclusion',
        'Pa': 'patches',
        'PS': 'pitted_surface',
        'RS': 'rolled_in_scale',
        'Sc': 'scratches'
    }
    
    all_samples = []
    
    for class_code in defect_classes:
        class_dir = os.path.join(args.neu_root, class_code)
        
        if not os.path.exists(class_dir):
            print(f'Warning: Directory not found: {class_dir}')
            continue
        
        for img_path in glob(os.path.join(class_dir, '*.bmp')):
            label = 'defective' if args.binary else class_names[class_code]
            
            # Store relative path from output directory
            rel_path = os.path.relpath(img_path, args.neu_root)
            
            all_samples.append({
                'path': rel_path,
                'label': label
            })
    
    print(f'Found {len(all_samples)} samples')
    
    # Split into train/test
    train_samples, test_samples = train_test_split(
        all_samples,
        test_size=args.test_split,
        random_state=42,
        stratify=[s['label'] for s in all_samples]
    )
    
    print(f'Train: {len(train_samples)}, Test: {len(test_samples)}')
    
    # Create symlink to images
    images_link = os.path.join(args.output, 'images')
    if not os.path.exists(images_link):
        os.symlink(args.neu_root, images_link)
    
    # Write manifests
    def write_manifest(samples, filename):
        filepath = os.path.join(args.output, filename)
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['path', 'label'])
            writer.writeheader()
            writer.writerows(samples)
        print(f'Written: {filepath}')
    
    write_manifest(train_samples, 'train.csv')
    write_manifest(test_samples, 'test.csv')
    write_manifest(all_samples, 'manifest.csv')
    
    # Print class distribution
    from collections import Counter
    label_counts = Counter(s['label'] for s in all_samples)
    print('\nClass distribution:')
    for label, count in sorted(label_counts.items()):
        print(f'  {label}: {count}')


if __name__ == '__main__':
    main()





