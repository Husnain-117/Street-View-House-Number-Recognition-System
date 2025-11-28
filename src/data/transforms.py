"""
Data Augmentation and Transforms for SVHN
Optimized for digit recognition robustness
"""

import torch
import torchvision.transforms as T
from typing import Tuple


# SVHN dataset statistics (computed from training set)
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)

# ImageNet statistics (for pretrained models)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(
    image_size: int = 32,
    use_imagenet_stats: bool = True,
    augmentation_level: str = 'medium'
) -> T.Compose:
    """
    Get training transforms with data augmentation
    
    Args:
        image_size: Target image size
        use_imagenet_stats: Use ImageNet stats (for pretrained models) or SVHN stats
        augmentation_level: 'light', 'medium', or 'heavy'
    
    Returns:
        Composed transforms
    """
    mean = IMAGENET_MEAN if use_imagenet_stats else SVHN_MEAN
    std = IMAGENET_STD if use_imagenet_stats else SVHN_STD
    
    # Base transforms
    base_transforms = [
        T.Resize((image_size, image_size)),
    ]
    
    # Augmentation based on level
    if augmentation_level == 'light':
        aug_transforms = [
            T.RandomAffine(
                degrees=5,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05)
            ),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    
    elif augmentation_level == 'medium':
        aug_transforms = [
            T.RandomAffine(
                degrees=10,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1),
                shear=5
            ),
            T.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.1,
                hue=0.05
            ),
            T.RandomPerspective(distortion_scale=0.1, p=0.3),
        ]
    
    else:  # heavy
        aug_transforms = [
            T.RandomAffine(
                degrees=15,
                translate=(0.15, 0.15),
                scale=(0.85, 1.15),
                shear=10
            ),
            T.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.2,
                hue=0.1
            ),
            T.RandomPerspective(distortion_scale=0.2, p=0.5),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            T.RandomErasing(p=0.2, scale=(0.02, 0.1)),
        ]
    
    # Final transforms
    final_transforms = [
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ]
    
    # Add RandomErasing after ToTensor for heavy augmentation
    if augmentation_level == 'heavy':
        final_transforms.append(
            T.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3))
        )
    
    return T.Compose(base_transforms + aug_transforms + final_transforms)


def get_val_transforms(
    image_size: int = 32,
    use_imagenet_stats: bool = True
) -> T.Compose:
    """
    Get validation/test transforms (no augmentation)
    
    Args:
        image_size: Target image size
        use_imagenet_stats: Use ImageNet stats (for pretrained models) or SVHN stats
    
    Returns:
        Composed transforms
    """
    mean = IMAGENET_MEAN if use_imagenet_stats else SVHN_MEAN
    std = IMAGENET_STD if use_imagenet_stats else SVHN_STD
    
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def get_inference_transforms(
    image_size: int = 32,
    use_imagenet_stats: bool = True
) -> T.Compose:
    """
    Get transforms for inference on new images
    Same as validation transforms
    """
    return get_val_transforms(image_size, use_imagenet_stats)


def denormalize(
    tensor: torch.Tensor,
    use_imagenet_stats: bool = True
) -> torch.Tensor:
    """
    Denormalize a tensor for visualization
    
    Args:
        tensor: Normalized image tensor (C, H, W) or (B, C, H, W)
        use_imagenet_stats: Whether ImageNet stats were used
    
    Returns:
        Denormalized tensor with values in [0, 1]
    """
    mean = IMAGENET_MEAN if use_imagenet_stats else SVHN_MEAN
    std = IMAGENET_STD if use_imagenet_stats else SVHN_STD
    
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    
    if tensor.dim() == 4:
        mean = mean.unsqueeze(0)
        std = std.unsqueeze(0)
    
    tensor = tensor * std.to(tensor.device) + mean.to(tensor.device)
    return torch.clamp(tensor, 0, 1)


class MixUp:
    """
    MixUp augmentation for improved generalization
    https://arxiv.org/abs/1710.09412
    """
    
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
    
    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply MixUp to a batch
        
        Returns:
            mixed_images, labels_a, labels_b, lambda
        """
        if self.alpha > 0:
            lam = torch.distributions.Beta(self.alpha, self.alpha).sample()
        else:
            lam = 1.0
        
        batch_size = images.size(0)
        index = torch.randperm(batch_size)
        
        mixed_images = lam * images + (1 - lam) * images[index]
        labels_a, labels_b = labels, labels[index]
        
        return mixed_images, labels_a, labels_b, lam


class CutMix:
    """
    CutMix augmentation
    https://arxiv.org/abs/1905.04899
    """
    
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
    
    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply CutMix to a batch
        
        Returns:
            mixed_images, labels_a, labels_b, lambda
        """
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample()
        
        batch_size = images.size(0)
        index = torch.randperm(batch_size)
        
        # Get bounding box
        W, H = images.size(3), images.size(2)
        cut_rat = torch.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = torch.randint(W, (1,)).item()
        cy = torch.randint(H, (1,)).item()
        
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(W, cx + cut_w // 2)
        y2 = min(H, cy + cut_h // 2)
        
        # Apply cutmix
        mixed_images = images.clone()
        mixed_images[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
        
        # Adjust lambda based on actual box size
        lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
        
        return mixed_images, labels, labels[index], lam
