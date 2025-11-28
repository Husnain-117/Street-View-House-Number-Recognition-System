"""
Professional Visualization Utilities for SVHN
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import torch
from pathlib import Path


# Set professional style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Color scheme
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'success': '#28A745',
    'warning': '#FFC107',
    'danger': '#DC3545',
    'info': '#17A2B8'
}


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str] = None,
    title: str = "Confusion Matrix",
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = 'Blues',
    normalize: bool = True,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot a professional confusion matrix
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        title: Plot title
        figsize: Figure size
        cmap: Colormap
        normalize: Whether to show percentages
        save_path: Optional path to save figure
    
    Returns:
        matplotlib Figure
    """
    if class_names is None:
        class_names = [str(i) for i in range(len(cm))]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Normalize if needed
    if normalize:
        cm_display = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm_display = np.nan_to_num(cm_display)
        fmt = '.2%'
    else:
        cm_display = cm
        fmt = 'd'
    
    # Create heatmap
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8},
        ax=ax
    )
    
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    return fig


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    train_accs: List[float] = None,
    val_accs: List[float] = None,
    title: str = "Training Progress",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot training and validation curves
    
    Args:
        train_losses: Training losses per epoch
        val_losses: Validation losses per epoch
        train_accs: Training accuracies per epoch
        val_accs: Validation accuracies per epoch
        title: Plot title
        save_path: Optional path to save figure
    
    Returns:
        matplotlib Figure
    """
    epochs = range(1, len(train_losses) + 1)
    
    if train_accs is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    else:
        fig, ax1 = plt.subplots(figsize=(8, 5))
    
    # Loss plot
    ax1.plot(epochs, train_losses, 'o-', color=COLORS['primary'], 
             label='Train Loss', linewidth=2, markersize=4)
    ax1.plot(epochs, val_losses, 's-', color=COLORS['secondary'], 
             label='Val Loss', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Loss Curves', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # Mark best epoch
    best_epoch = np.argmin(val_losses) + 1
    ax1.axvline(x=best_epoch, color=COLORS['success'], linestyle='--', 
                alpha=0.7, label=f'Best: Epoch {best_epoch}')
    
    # Accuracy plot
    if train_accs is not None:
        ax2.plot(epochs, [a * 100 for a in train_accs], 'o-', 
                color=COLORS['primary'], label='Train Acc', linewidth=2, markersize=4)
        ax2.plot(epochs, [a * 100 for a in val_accs], 's-', 
                color=COLORS['secondary'], label='Val Acc', linewidth=2, markersize=4)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_title('Accuracy Curves', fontsize=12, fontweight='bold')
        ax2.legend(loc='lower right')
        ax2.grid(True, alpha=0.3)
        
        # Mark best accuracy
        best_acc_epoch = np.argmax(val_accs) + 1
        best_acc = max(val_accs) * 100
        ax2.axhline(y=best_acc, color=COLORS['success'], linestyle='--', 
                   alpha=0.7, label=f'Best: {best_acc:.2f}%')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")
    
    return fig


def plot_sample_predictions(
    images: torch.Tensor,
    predictions: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray = None,
    n_samples: int = 16,
    title: str = "Sample Predictions",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot sample predictions with true labels
    
    Args:
        images: Tensor of images (N, C, H, W)
        predictions: Model predictions
        labels: Ground truth labels
        confidences: Prediction confidences
        n_samples: Number of samples to show
        title: Plot title
        save_path: Optional path to save figure
    
    Returns:
        matplotlib Figure
    """
    n_cols = 4
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))
    axes = axes.flatten()
    
    for i in range(n_samples):
        img = images[i]
        if isinstance(img, torch.Tensor):
            img = img.permute(1, 2, 0).numpy()
            # Denormalize
            img = (img - img.min()) / (img.max() - img.min())
        
        axes[i].imshow(img)
        
        pred = predictions[i]
        true = labels[i]
        correct = pred == true
        
        color = 'green' if correct else 'red'
        
        if confidences is not None:
            conf = confidences[i] * 100
            title_text = f"Pred: {pred} ({conf:.1f}%)\nTrue: {true}"
        else:
            title_text = f"Pred: {pred} | True: {true}"
        
        axes[i].set_title(title_text, fontsize=10, color=color, fontweight='bold')
        axes[i].axis('off')
    
    # Hide empty subplots
    for i in range(n_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_class_distribution(
    labels: np.ndarray,
    title: str = "Class Distribution",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot distribution of classes with professional styling
    """
    unique, counts = np.unique(labels, return_counts=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, 10))
    bars = ax.bar(unique, counts, color=colors, edgecolor='white', linewidth=2)
    
    # Add value labels
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.annotate(f'{count:,}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 5),
                   textcoords="offset points",
                   ha='center', va='bottom',
                   fontsize=10, fontweight='bold')
    
    # Add percentage labels inside bars
    total = len(labels)
    for bar, count in zip(bars, counts):
        pct = count / total * 100
        ax.annotate(f'{pct:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2),
                   ha='center', va='center',
                   fontsize=9, color='white', fontweight='bold')
    
    ax.set_xlabel('Digit Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(range(10))
    ax.set_xticklabels([str(i) for i in range(10)])
    
    # Add grid
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_error_analysis(
    confusion_pairs: List[Tuple[int, int, int]],
    title: str = "Most Confused Digit Pairs",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot analysis of most confused digit pairs
    
    Args:
        confusion_pairs: List of (true, pred, count) tuples
        title: Plot title
        save_path: Optional path to save figure
    
    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    labels = [f"{true}→{pred}" for true, pred, _ in confusion_pairs]
    counts = [count for _, _, count in confusion_pairs]
    
    colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(counts)))
    
    bars = ax.barh(labels, counts, color=colors, edgecolor='white', linewidth=1.5)
    
    # Add count labels
    for bar, count in zip(bars, counts):
        ax.annotate(f'{count:,}',
                   xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
                   xytext=(5, 0),
                   textcoords="offset points",
                   ha='left', va='center',
                   fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Error Count', fontsize=12, fontweight='bold')
    ax.set_ylabel('True → Predicted', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    
    ax.xaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_per_class_metrics(
    metrics: Dict,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot precision, recall, F1 for each class
    
    Args:
        metrics: Dictionary with 'precision', 'recall', 'f1' arrays
        save_path: Optional path to save figure
    
    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(10)
    width = 0.25
    
    bars1 = ax.bar(x - width, metrics['precision'], width, 
                   label='Precision', color=COLORS['primary'], edgecolor='white')
    bars2 = ax.bar(x, metrics['recall'], width, 
                   label='Recall', color=COLORS['secondary'], edgecolor='white')
    bars3 = ax.bar(x + width, metrics['f1'], width, 
                   label='F1-Score', color=COLORS['success'], edgecolor='white')
    
    ax.set_xlabel('Digit Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(10)])
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.1)
    
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0.1:
                ax.annotate(f'{height:.2f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom',
                           fontsize=8, rotation=90)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def create_results_summary(
    metrics: Dict,
    history: Dict,
    save_dir: str = 'reports'
) -> None:
    """
    Create a comprehensive results summary with all visualizations
    
    Args:
        metrics: Evaluation metrics dictionary
        history: Training history dictionary
        save_dir: Directory to save figures
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    print("\nGenerating results summary...")
    
    # 1. Training curves
    plot_training_curves(
        history['train_losses'],
        history['val_losses'],
        history.get('train_accs'),
        history.get('val_accs'),
        save_path=f"{save_dir}/training_curves.png"
    )
    
    # 2. Confusion matrix
    plot_confusion_matrix(
        metrics['confusion_matrix'],
        save_path=f"{save_dir}/confusion_matrix.png"
    )
    
    # 3. Per-class metrics
    plot_per_class_metrics(
        metrics,
        save_path=f"{save_dir}/per_class_metrics.png"
    )
    
    print(f"\nAll visualizations saved to {save_dir}/")
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Overall Accuracy:     {metrics['accuracy']*100:.2f}%")
    print(f"Macro F1-Score:       {metrics['macro_f1']:.4f}")
    print(f"Weighted F1-Score:    {metrics['weighted_f1']:.4f}")
    print(f"Best Validation Acc:  {history.get('best_val_acc', 0)*100:.2f}%")
    print("=" * 60)
