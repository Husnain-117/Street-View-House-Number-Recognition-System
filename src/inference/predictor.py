"""
Inference Utilities for SVHN Recognition
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional, Union
from pathlib import Path

from ..data.transforms import get_inference_transforms, denormalize


class DigitPredictor:
    """
    Single digit prediction from cropped images
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: str = 'cuda',
        image_size: int = 32
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.transform = get_inference_transforms(image_size=image_size)
    
    @torch.no_grad()
    def predict(
        self,
        image: Union[Image.Image, np.ndarray, torch.Tensor]
    ) -> Tuple[int, float]:
        """
        Predict digit from a single image
        
        Args:
            image: PIL Image, numpy array, or tensor
        
        Returns:
            (predicted_digit, confidence)
        """
        # Convert to PIL if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        elif isinstance(image, torch.Tensor):
            if image.dim() == 3:
                image = image.permute(1, 2, 0).numpy()
                image = (image * 255).astype(np.uint8)
                image = Image.fromarray(image)
        
        # Apply transforms
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        output = self.model(tensor)
        probs = F.softmax(output, dim=1)
        
        confidence, prediction = probs.max(1)
        
        return prediction.item(), confidence.item()
    
    @torch.no_grad()
    def predict_batch(
        self,
        images: List[Union[Image.Image, np.ndarray]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict digits from a batch of images
        
        Args:
            images: List of images
        
        Returns:
            (predictions, confidences) arrays
        """
        tensors = []
        for img in images:
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)
            tensors.append(self.transform(img))
        
        batch = torch.stack(tensors).to(self.device)
        
        outputs = self.model(batch)
        probs = F.softmax(outputs, dim=1)
        
        confidences, predictions = probs.max(1)
        
        return predictions.cpu().numpy(), confidences.cpu().numpy()
    
    @torch.no_grad()
    def predict_with_topk(
        self,
        image: Union[Image.Image, np.ndarray],
        k: int = 3
    ) -> List[Tuple[int, float]]:
        """
        Get top-k predictions with confidences
        
        Args:
            image: Input image
            k: Number of top predictions
        
        Returns:
            List of (digit, confidence) tuples
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        output = self.model(tensor)
        probs = F.softmax(output, dim=1)
        
        topk_probs, topk_indices = probs.topk(k, dim=1)
        
        results = []
        for prob, idx in zip(topk_probs[0], topk_indices[0]):
            results.append((idx.item(), prob.item()))
        
        return results


class SequencePredictor:
    """
    Predict full house numbers from images with multiple digits
    """
    
    def __init__(
        self,
        digit_predictor: DigitPredictor,
        detector: Optional[torch.nn.Module] = None
    ):
        self.digit_predictor = digit_predictor
        self.detector = detector
    
    def predict_from_crops(
        self,
        digit_crops: List[Image.Image]
    ) -> Tuple[str, List[float]]:
        """
        Predict house number from pre-cropped digit images
        
        Args:
            digit_crops: List of cropped digit images (left to right)
        
        Returns:
            (house_number_string, list_of_confidences)
        """
        predictions = []
        confidences = []
        
        for crop in digit_crops:
            pred, conf = self.digit_predictor.predict(crop)
            predictions.append(str(pred))
            confidences.append(conf)
        
        return ''.join(predictions), confidences
    
    def predict_from_boxes(
        self,
        image: Image.Image,
        boxes: List[Tuple[int, int, int, int]]
    ) -> Tuple[str, List[float]]:
        """
        Predict house number given bounding boxes
        
        Args:
            image: Full image
            boxes: List of (x1, y1, x2, y2) bounding boxes, sorted left to right
        
        Returns:
            (house_number_string, list_of_confidences)
        """
        # Sort boxes by x-coordinate
        sorted_boxes = sorted(boxes, key=lambda b: b[0])
        
        # Crop digits
        crops = []
        for x1, y1, x2, y2 in sorted_boxes:
            crop = image.crop((x1, y1, x2, y2))
            crops.append(crop)
        
        return self.predict_from_crops(crops)
    
    def predict_with_detection(
        self,
        image: Image.Image
    ) -> Tuple[str, List[Tuple[int, int, int, int]], List[float]]:
        """
        Detect and predict house number from full image
        
        Args:
            image: Full street view image
        
        Returns:
            (house_number_string, boxes, confidences)
        """
        if self.detector is None:
            raise ValueError("No detector provided. Use predict_from_boxes instead.")
        
        # Run detection
        # This would use YOLO or similar detector
        # For now, placeholder
        raise NotImplementedError("Detection not yet implemented")


def load_predictor(
    checkpoint_path: str,
    model_type: str = 'resnet18',
    device: str = 'cuda'
) -> DigitPredictor:
    """
    Load a trained model and create predictor
    
    Args:
        checkpoint_path: Path to model checkpoint
        model_type: Model architecture
        device: Device to use
    
    Returns:
        DigitPredictor instance
    """
    from ..models.classifier import create_resnet_classifier, DigitClassifier
    
    # Create model
    if model_type == 'custom':
        model = DigitClassifier(num_classes=10)
    else:
        model = create_resnet_classifier(
            num_classes=10,
            pretrained=False,
            model_name=model_type
        )
    
    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return DigitPredictor(model, device=device)
