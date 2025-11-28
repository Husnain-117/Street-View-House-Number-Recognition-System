"""
Digit Classification Models for SVHN
Includes custom CNN and pretrained ResNet variants
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Optional, Tuple


class DigitClassifier(nn.Module):
    """
    Custom CNN for digit classification
    Lightweight and fast for baseline experiments
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        dropout: float = 0.5,
        input_size: int = 32
    ):
        super().__init__()
        
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )
        
        # Calculate feature size
        feature_size = (input_size // 8) ** 2 * 128
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before classification layer"""
        return self.features(x)


def create_resnet_classifier(
    num_classes: int = 10,
    pretrained: bool = True,
    model_name: str = 'resnet18',
    dropout: float = 0.5,
    freeze_backbone: bool = False
) -> nn.Module:
    """
    Create a ResNet-based classifier with pretrained weights
    
    Args:
        num_classes: Number of output classes
        pretrained: Use ImageNet pretrained weights
        model_name: 'resnet18', 'resnet34', or 'resnet50'
        dropout: Dropout rate before final layer
        freeze_backbone: Freeze all layers except classifier
    
    Returns:
        Modified ResNet model
    """
    # Load pretrained model
    if model_name == 'resnet18':
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = 512
    elif model_name == 'resnet34':
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet34(weights=weights)
        in_features = 512
    elif model_name == 'resnet50':
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = 2048
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Freeze backbone if requested
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    
    # Replace final fully connected layer
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes)
    )
    
    return model


def create_efficientnet_classifier(
    num_classes: int = 10,
    pretrained: bool = True,
    model_name: str = 'efficientnet_b0',
    dropout: float = 0.5
) -> nn.Module:
    """
    Create an EfficientNet-based classifier
    
    Args:
        num_classes: Number of output classes
        pretrained: Use ImageNet pretrained weights
        model_name: 'efficientnet_b0', 'efficientnet_b1', etc.
        dropout: Dropout rate
    
    Returns:
        Modified EfficientNet model
    """
    if model_name == 'efficientnet_b0':
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = 1280
    elif model_name == 'efficientnet_b1':
        weights = models.EfficientNet_B1_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b1(weights=weights)
        in_features = 1280
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Replace classifier
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes)
    )
    
    return model


class EnsembleClassifier(nn.Module):
    """
    Ensemble of multiple classifiers for improved accuracy
    """
    
    def __init__(self, models: list, weights: Optional[list] = None):
        super().__init__()
        self.models = nn.ModuleList(models)
        
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        self.weights = weights
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for model, weight in zip(self.models, self.weights):
            outputs.append(weight * F.softmax(model(x), dim=1))
        
        return torch.stack(outputs).sum(dim=0)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            probs = self.forward(x)
            return probs.argmax(dim=1)


class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing Cross Entropy Loss
    Helps prevent overconfident predictions
    """
    
    def __init__(self, num_classes: int = 10, smoothing: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.log_softmax(dim=-1)
        
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count total and trainable parameters
    
    Returns:
        (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_model_summary(model: nn.Module, input_size: Tuple[int, ...] = (1, 3, 32, 32)):
    """Print model summary"""
    total, trainable = count_parameters(model)
    
    print("=" * 60)
    print(f"Model: {model.__class__.__name__}")
    print("=" * 60)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Non-trainable:        {total - trainable:,}")
    print("=" * 60)
    
    # Test forward pass
    device = next(model.parameters()).device
    x = torch.randn(*input_size).to(device)
    
    model.eval()  # Set to eval mode for batch norm
    with torch.no_grad():
        output = model(x)
    model.train()  # Set back to train mode
    
    print(f"Input shape:  {list(x.shape)}")
    print(f"Output shape: {list(output.shape)}")
    print("=" * 60)
