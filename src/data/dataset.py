"""
SVHN Dataset Classes
Handles both Format 2 (cropped digits) and Format 1 (full images with bboxes)
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import scipy.io as sio
import h5py
from typing import Optional, Callable, Tuple, List, Dict


class SVHNDataset(Dataset):
    """
    SVHN Format 2 Dataset - Cropped single digits (32x32)
    
    Args:
        data_dir: Path to directory containing .mat files
        split: 'train', 'test', or 'extra'
        transform: Optional transforms to apply
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None
    ):
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        
        # Load the .mat file
        mat_file = os.path.join(data_dir, f'{split}_32x32.mat')
        
        if not os.path.exists(mat_file):
            raise FileNotFoundError(
                f"Dataset file not found: {mat_file}\n"
                f"Please download SVHN Format 2 data first."
            )
        
        print(f"Loading {split} dataset from {mat_file}...")
        
        # Load data - handle both old and new scipy formats
        try:
            data = sio.loadmat(mat_file)
        except NotImplementedError:
            # For MATLAB v7.3 files, use h5py
            with h5py.File(mat_file, 'r') as f:
                self.images = np.array(f['X']).transpose(3, 2, 0, 1)
                self.labels = np.array(f['y']).flatten()
        else:
            # Standard .mat format: X is (32, 32, 3, N), y is (N, 1)
            self.images = data['X'].transpose(3, 0, 1, 2)  # (N, 32, 32, 3)
            self.labels = data['y'].flatten()
        
        # Convert label 10 to 0 (SVHN uses 10 for digit '0')
        self.labels = np.where(self.labels == 10, 0, self.labels)
        
        print(f"Loaded {len(self.images)} images, {len(np.unique(self.labels))} classes")
        
        # Compute class distribution
        self.class_counts = np.bincount(self.labels, minlength=10)
        
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = self.images[idx]  # (32, 32, 3) uint8
        label = int(self.labels[idx])
        
        # Convert to PIL for transforms
        image = Image.fromarray(image)
        
        if self.transform:
            image = self.transform(image)
        else:
            # Default: convert to tensor and normalize
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        return image, label
    
    def get_class_weights(self) -> torch.Tensor:
        """Compute class weights for imbalanced dataset handling"""
        total = len(self.labels)
        weights = total / (10 * self.class_counts)
        return torch.FloatTensor(weights)
    
    def get_sample_images(self, n_per_class: int = 5) -> Dict[int, List[np.ndarray]]:
        """Get sample images for each class for visualization"""
        samples = {i: [] for i in range(10)}
        
        for idx, label in enumerate(self.labels):
            if len(samples[label]) < n_per_class:
                samples[label].append(self.images[idx])
            
            # Check if we have enough samples
            if all(len(v) >= n_per_class for v in samples.values()):
                break
                
        return samples


class SVHNFullDataset(Dataset):
    """
    SVHN Format 1 Dataset - Full images with bounding boxes
    For sequence recognition and detection tasks
    
    Args:
        data_dir: Path to directory containing full images and digitStruct.mat
        split: 'train' or 'test'
        transform: Optional transforms to apply
        max_digits: Maximum number of digits to consider per image
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        max_digits: int = 5
    ):
        self.data_dir = os.path.join(data_dir, split)
        self.split = split
        self.transform = transform
        self.max_digits = max_digits
        
        # Parse digitStruct.mat for annotations
        self.annotations = self._load_annotations()
        
        print(f"Loaded {len(self.annotations)} images with annotations")
    
    def _load_annotations(self) -> List[Dict]:
        """Load bounding box annotations from digitStruct.mat"""
        mat_file = os.path.join(self.data_dir, 'digitStruct.mat')
        
        if not os.path.exists(mat_file):
            raise FileNotFoundError(
                f"Annotation file not found: {mat_file}\n"
                f"Please download SVHN Format 1 data."
            )
        
        annotations = []
        
        with h5py.File(mat_file, 'r') as f:
            digitStruct = f['digitStruct']
            names = digitStruct['name']
            bboxes = digitStruct['bbox']
            
            for i in range(len(names)):
                # Get filename
                name_ref = names[i][0]
                name = ''.join(chr(c[0]) for c in f[name_ref])
                
                # Get bounding boxes
                bbox_ref = bboxes[i][0]
                bbox_data = f[bbox_ref]
                
                # Parse bbox attributes
                boxes = []
                n_boxes = len(f[bbox_data['label'][0][0]]) if len(bbox_data['label'].shape) > 1 else 1
                
                for j in range(n_boxes):
                    if n_boxes == 1:
                        label = int(f[bbox_data['label'][0][0]][0][0]) if len(bbox_data['label'].shape) > 1 else int(bbox_data['label'][0][0])
                        left = float(bbox_data['left'][0][0])
                        top = float(bbox_data['top'][0][0])
                        width = float(bbox_data['width'][0][0])
                        height = float(bbox_data['height'][0][0])
                    else:
                        label = int(f[bbox_data['label'][j][0]][0][0])
                        left = float(f[bbox_data['left'][j][0]][0][0])
                        top = float(f[bbox_data['top'][j][0]][0][0])
                        width = float(f[bbox_data['width'][j][0]][0][0])
                        height = float(f[bbox_data['height'][j][0]][0][0])
                    
                    # Convert label 10 to 0
                    label = 0 if label == 10 else label
                    
                    boxes.append({
                        'label': label,
                        'left': left,
                        'top': top,
                        'width': width,
                        'height': height
                    })
                
                # Sort boxes by x-coordinate (left to right)
                boxes.sort(key=lambda x: x['left'])
                
                annotations.append({
                    'filename': name,
                    'boxes': boxes,
                    'sequence': ''.join(str(b['label']) for b in boxes)
                })
        
        return annotations
    
    def __len__(self) -> int:
        return len(self.annotations)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        ann = self.annotations[idx]
        
        # Load image
        img_path = os.path.join(self.data_dir, ann['filename'])
        image = Image.open(img_path).convert('RGB')
        
        # Prepare target
        target = {
            'boxes': torch.tensor([[b['left'], b['top'], 
                                   b['left'] + b['width'], 
                                   b['top'] + b['height']] 
                                  for b in ann['boxes']], dtype=torch.float32),
            'labels': torch.tensor([b['label'] for b in ann['boxes']], dtype=torch.long),
            'sequence': ann['sequence']
        }
        
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        return image, target


def create_data_loaders(
    data_dir: str,
    batch_size: int = 128,
    num_workers: int = 4,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
    val_split: float = 0.1,
    use_extra: bool = False
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train, validation, and test data loaders
    
    Args:
        data_dir: Path to SVHN data
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        train_transform: Transforms for training data
        val_transform: Transforms for validation/test data
        val_split: Fraction of training data to use for validation
        use_extra: Whether to include extra training data
    
    Returns:
        train_loader, val_loader, test_loader
    """
    from torch.utils.data import DataLoader, random_split
    
    # Load datasets
    train_dataset = SVHNDataset(data_dir, split='train', transform=train_transform)
    test_dataset = SVHNDataset(data_dir, split='test', transform=val_transform)
    
    # Create validation split from training data
    val_size = int(len(train_dataset) * val_split)
    train_size = len(train_dataset) - val_size
    
    train_subset, val_subset = random_split(
        train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Optionally add extra data
    if use_extra:
        try:
            extra_dataset = SVHNDataset(data_dir, split='extra', transform=train_transform)
            train_subset = torch.utils.data.ConcatDataset([train_subset, extra_dataset])
            print(f"Added {len(extra_dataset)} extra training samples")
        except FileNotFoundError:
            print("Extra dataset not found, skipping...")
    
    # Create data loaders
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_subset):,}")
    print(f"  Val:   {val_size:,}")
    print(f"  Test:  {len(test_dataset):,}")
    
    return train_loader, val_loader, test_loader
