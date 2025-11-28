"""
Evaluation Metrics for SVHN Classification
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from typing import Dict, Tuple
import torch


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    num_classes: int = 10
) -> Dict:
    """
    Compute comprehensive classification metrics
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        num_classes: Number of classes
    
    Returns:
        Dictionary with all metrics
    """
    # Overall accuracy
    accuracy = accuracy_score(labels, predictions)
    
    # Per-class metrics
    precision = precision_score(labels, predictions, average=None, zero_division=0)
    recall = recall_score(labels, predictions, average=None, zero_division=0)
    f1 = f1_score(labels, predictions, average=None, zero_division=0)
    
    # Macro averages
    macro_precision = precision_score(labels, predictions, average='macro', zero_division=0)
    macro_recall = recall_score(labels, predictions, average='macro', zero_division=0)
    macro_f1 = f1_score(labels, predictions, average='macro', zero_division=0)
    
    # Weighted averages (accounts for class imbalance)
    weighted_precision = precision_score(labels, predictions, average='weighted', zero_division=0)
    weighted_recall = recall_score(labels, predictions, average='weighted', zero_division=0)
    weighted_f1 = f1_score(labels, predictions, average='weighted', zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(labels, predictions, labels=list(range(num_classes)))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1,
        'confusion_matrix': cm
    }


def compute_confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    num_classes: int = 10,
    normalize: bool = True
) -> np.ndarray:
    """
    Compute confusion matrix
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        num_classes: Number of classes
        normalize: Normalize by row (true labels)
    
    Returns:
        Confusion matrix array
    """
    cm = confusion_matrix(labels, predictions, labels=list(range(num_classes)))
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)  # Handle division by zero
    
    return cm


def print_classification_report(
    predictions: np.ndarray,
    labels: np.ndarray,
    class_names: list = None
) -> str:
    """
    Print detailed classification report
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        class_names: Optional list of class names
    
    Returns:
        Report string
    """
    if class_names is None:
        class_names = [str(i) for i in range(10)]
    
    report = classification_report(
        labels, predictions,
        target_names=class_names,
        digits=4
    )
    
    print("\n" + "=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(report)
    
    return report


def find_difficult_samples(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str = 'cuda',
    top_k: int = 100
) -> Tuple[list, list, list]:
    """
    Find the most difficult samples (highest loss / lowest confidence)
    
    Args:
        model: Trained model
        dataloader: Data loader
        device: Device to use
        top_k: Number of difficult samples to return
    
    Returns:
        indices, images, labels of difficult samples
    """
    model.eval()
    
    all_losses = []
    all_indices = []
    all_images = []
    all_labels = []
    all_preds = []
    
    criterion = torch.nn.CrossEntropyLoss(reduction='none')
    
    with torch.no_grad():
        idx = 0
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            losses = criterion(outputs, labels)
            
            for i in range(len(images)):
                all_losses.append(losses[i].item())
                all_indices.append(idx)
                all_images.append(images[i].cpu())
                all_labels.append(labels[i].item())
                all_preds.append(outputs[i].argmax().item())
                idx += 1
    
    # Sort by loss (descending)
    sorted_indices = np.argsort(all_losses)[::-1][:top_k]
    
    difficult_images = [all_images[i] for i in sorted_indices]
    difficult_labels = [all_labels[i] for i in sorted_indices]
    difficult_preds = [all_preds[i] for i in sorted_indices]
    
    return difficult_images, difficult_labels, difficult_preds


def compute_per_class_accuracy(
    predictions: np.ndarray,
    labels: np.ndarray,
    num_classes: int = 10
) -> np.ndarray:
    """
    Compute accuracy for each class
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        num_classes: Number of classes
    
    Returns:
        Array of per-class accuracies
    """
    accuracies = np.zeros(num_classes)
    
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() > 0:
            accuracies[c] = (predictions[mask] == c).mean()
    
    return accuracies


def analyze_confusion_pairs(
    predictions: np.ndarray,
    labels: np.ndarray,
    top_k: int = 10
) -> list:
    """
    Find the most commonly confused digit pairs
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        top_k: Number of top pairs to return
    
    Returns:
        List of (true_label, pred_label, count) tuples
    """
    confusion_counts = {}
    
    for pred, true in zip(predictions, labels):
        if pred != true:
            pair = (int(true), int(pred))
            confusion_counts[pair] = confusion_counts.get(pair, 0) + 1
    
    # Sort by count
    sorted_pairs = sorted(confusion_counts.items(), key=lambda x: -x[1])[:top_k]
    
    result = [(pair[0], pair[1], count) for pair, count in sorted_pairs]
    
    print("\nTop Confused Pairs:")
    print("-" * 40)
    for true, pred, count in result:
        print(f"  {true} → {pred}: {count} times")
    
    return result
