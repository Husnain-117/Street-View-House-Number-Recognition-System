"""
Data Utilities for SVHN Dataset
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from typing import Dict, List, Optional, Tuple
import torch


def load_svhn_mat(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load SVHN .mat file and return images and labels
    
    Args:
        filepath: Path to .mat file
    
    Returns:
        images: (N, 32, 32, 3) uint8 array
        labels: (N,) int array with values 0-9
    """
    data = sio.loadmat(filepath)
    
    # X is (32, 32, 3, N), transpose to (N, 32, 32, 3)
    images = data['X'].transpose(3, 0, 1, 2)
    
    # y is (N, 1), flatten and convert 10 -> 0
    labels = data['y'].flatten()
    labels = np.where(labels == 10, 0, labels)
    
    return images, labels


def visualize_samples(
    images: np.ndarray,
    labels: np.ndarray,
    n_samples: int = 25,
    title: str = "SVHN Samples",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Visualize sample images in a grid
    
    Args:
        images: (N, 32, 32, 3) array
        labels: (N,) array
        n_samples: Number of samples to show
        title: Plot title
        save_path: Optional path to save figure
    
    Returns:
        matplotlib Figure
    """
    n_cols = 5
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2.5 * n_rows))
    axes = axes.flatten()
    
    indices = np.random.choice(len(images), min(n_samples, len(images)), replace=False)
    
    for i, idx in enumerate(indices):
        axes[i].imshow(images[idx])
        axes[i].set_title(f"Label: {labels[idx]}", fontsize=10)
        axes[i].axis('off')
    
    # Hide empty subplots
    for i in range(len(indices), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    return fig


def visualize_class_samples(
    images: np.ndarray,
    labels: np.ndarray,
    n_per_class: int = 5,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Visualize samples from each class
    
    Args:
        images: (N, 32, 32, 3) array
        labels: (N,) array
        n_per_class: Number of samples per class
        save_path: Optional path to save figure
    
    Returns:
        matplotlib Figure
    """
    fig, axes = plt.subplots(10, n_per_class, figsize=(2 * n_per_class, 20))
    
    for digit in range(10):
        digit_indices = np.where(labels == digit)[0]
        selected = np.random.choice(digit_indices, min(n_per_class, len(digit_indices)), replace=False)
        
        for j, idx in enumerate(selected):
            axes[digit, j].imshow(images[idx])
            axes[digit, j].axis('off')
            if j == 0:
                axes[digit, j].set_ylabel(f"Digit {digit}", fontsize=12, rotation=0, labelpad=30)
    
    plt.suptitle("Samples per Digit Class", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_class_distribution(
    labels: np.ndarray,
    title: str = "Class Distribution",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot distribution of classes
    
    Args:
        labels: (N,) array of labels
        title: Plot title
        save_path: Optional path to save figure
    
    Returns:
        matplotlib Figure
    """
    unique, counts = np.unique(labels, return_counts=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0, 1, 10))
    bars = ax.bar(unique, counts, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                f'{count:,}', ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Digit Class', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(range(10))
    ax.grid(axis='y', alpha=0.3)
    
    # Add percentage annotations
    total = len(labels)
    for i, count in enumerate(counts):
        pct = count / total * 100
        ax.annotate(f'{pct:.1f}%', xy=(i, count/2), ha='center', 
                   fontsize=9, color='white', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def compute_dataset_statistics(images: np.ndarray) -> Dict[str, Tuple[float, ...]]:
    """
    Compute mean and std for normalization
    
    Args:
        images: (N, H, W, 3) uint8 array
    
    Returns:
        Dict with 'mean' and 'std' tuples (per channel)
    """
    # Convert to float [0, 1]
    images_float = images.astype(np.float32) / 255.0
    
    # Compute per-channel statistics
    mean = tuple(images_float.mean(axis=(0, 1, 2)))
    std = tuple(images_float.std(axis=(0, 1, 2)))
    
    print(f"Dataset Statistics:")
    print(f"  Mean: ({mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f})")
    print(f"  Std:  ({std[0]:.4f}, {std[1]:.4f}, {std[2]:.4f})")
    
    return {'mean': mean, 'std': std}


def analyze_difficult_pairs(
    predictions: np.ndarray,
    labels: np.ndarray
) -> Dict[Tuple[int, int], int]:
    """
    Analyze which digit pairs are most commonly confused
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
    
    Returns:
        Dict mapping (true_label, pred_label) -> count
    """
    confusion_pairs = {}
    
    for pred, true in zip(predictions, labels):
        if pred != true:
            pair = (int(true), int(pred))
            confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
    
    # Sort by frequency
    sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: -x[1])
    
    print("\nMost Confused Digit Pairs:")
    print("-" * 40)
    for (true, pred), count in sorted_pairs[:10]:
        print(f"  True: {true} -> Predicted: {pred} | Count: {count}")
    
    return dict(sorted_pairs)


def create_error_analysis_grid(
    images: torch.Tensor,
    predictions: np.ndarray,
    labels: np.ndarray,
    n_samples: int = 20,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create a grid showing misclassified examples
    
    Args:
        images: Tensor of images
        predictions: Model predictions
        labels: Ground truth labels
        n_samples: Number of errors to show
        save_path: Optional path to save figure
    
    Returns:
        matplotlib Figure
    """
    # Find misclassified indices
    errors = np.where(predictions != labels)[0]
    
    if len(errors) == 0:
        print("No errors found!")
        return None
    
    n_samples = min(n_samples, len(errors))
    selected = np.random.choice(errors, n_samples, replace=False)
    
    n_cols = 5
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2.5 * n_rows))
    axes = axes.flatten()
    
    for i, idx in enumerate(selected):
        img = images[idx]
        if isinstance(img, torch.Tensor):
            img = img.permute(1, 2, 0).numpy()
            img = (img - img.min()) / (img.max() - img.min())  # Normalize for display
        
        axes[i].imshow(img)
        axes[i].set_title(f"True: {labels[idx]} | Pred: {predictions[idx]}", 
                         fontsize=10, color='red')
        axes[i].axis('off')
    
    for i in range(n_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle("Misclassified Examples", fontsize=14, fontweight='bold', color='red')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig
