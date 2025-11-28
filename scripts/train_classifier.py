"""
Train Digit Classifier on SVHN Dataset
Optimized for RTX 4050 GPU
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import SVHNDataset, create_data_loaders
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.classifier import (
    DigitClassifier, 
    create_resnet_classifier,
    LabelSmoothingLoss,
    get_model_summary
)
from src.training.trainer import Trainer, create_optimizer, create_scheduler
from src.training.metrics import compute_metrics, print_classification_report
from src.visualization.plots import create_results_summary, plot_confusion_matrix


def parse_args():
    parser = argparse.ArgumentParser(description='Train SVHN Digit Classifier')
    
    # Data
    parser.add_argument('--data-dir', type=str, default='data/raw',
                       help='Path to SVHN data directory')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for training')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--val-split', type=float, default=0.1,
                       help='Fraction of training data for validation')
    
    # Model
    parser.add_argument('--model', type=str, default='resnet18',
                       choices=['custom', 'resnet18', 'resnet34', 'efficientnet_b0'],
                       help='Model architecture')
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='Use pretrained weights')
    parser.add_argument('--dropout', type=float, default=0.5,
                       help='Dropout rate')
    
    # Training
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--optimizer', type=str, default='adamw',
                       choices=['adam', 'adamw', 'sgd'],
                       help='Optimizer')
    parser.add_argument('--scheduler', type=str, default='cosine',
                       choices=['cosine', 'step', 'plateau'],
                       help='Learning rate scheduler')
    parser.add_argument('--label-smoothing', type=float, default=0.1,
                       help='Label smoothing factor')
    parser.add_argument('--early-stopping', type=int, default=10,
                       help='Early stopping patience')
    
    # Augmentation
    parser.add_argument('--aug-level', type=str, default='medium',
                       choices=['light', 'medium', 'heavy'],
                       help='Data augmentation level')
    parser.add_argument('--image-size', type=int, default=32,
                       help='Input image size')
    
    # Hardware
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--amp', action='store_true', default=True,
                       help='Use automatic mixed precision')
    
    # Output
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--experiment', type=str, default='svhn_classifier',
                       help='Experiment name')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Setup
    print("=" * 60)
    print("SVHN Digit Classifier Training")
    print("=" * 60)
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = 'cpu'
        args.amp = False
    
    if args.device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Create output directories
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path('reports').mkdir(parents=True, exist_ok=True)
    
    # Data transforms
    print("\nSetting up data transforms...")
    train_transform = get_train_transforms(
        image_size=args.image_size,
        use_imagenet_stats=args.model != 'custom',
        augmentation_level=args.aug_level
    )
    val_transform = get_val_transforms(
        image_size=args.image_size,
        use_imagenet_stats=args.model != 'custom'
    )
    
    # Data loaders
    print("\nLoading datasets...")
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_transform=train_transform,
        val_transform=val_transform,
        val_split=args.val_split
    )
    
    # Model
    print("\nCreating model...")
    if args.model == 'custom':
        model = DigitClassifier(
            num_classes=10,
            dropout=args.dropout,
            input_size=args.image_size
        )
    elif args.model.startswith('resnet'):
        model = create_resnet_classifier(
            num_classes=10,
            pretrained=args.pretrained,
            model_name=args.model,
            dropout=args.dropout
        )
    else:
        from src.models.classifier import create_efficientnet_classifier
        model = create_efficientnet_classifier(
            num_classes=10,
            pretrained=args.pretrained,
            model_name=args.model,
            dropout=args.dropout
        )
    
    get_model_summary(model)
    
    # Loss function
    if args.label_smoothing > 0:
        criterion = LabelSmoothingLoss(num_classes=10, smoothing=args.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = create_optimizer(
        model,
        optimizer_name=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Scheduler
    scheduler = create_scheduler(
        optimizer,
        scheduler_name=args.scheduler,
        epochs=args.epochs
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=args.device,
        use_amp=args.amp,
        log_dir='runs',
        checkpoint_dir=args.output_dir,
        experiment_name=args.experiment
    )
    
    # Train
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    history = trainer.train(
        epochs=args.epochs,
        early_stopping_patience=args.early_stopping,
        save_best=True
    )
    
    # Evaluate on test set
    print("\n" + "=" * 60)
    print("Evaluating on Test Set")
    print("=" * 60)
    
    # Load best model
    trainer.load_checkpoint('best_model.pth')
    
    # Evaluate
    model.eval()
    all_preds = []
    all_labels = []
    all_images = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(args.device)
            outputs = model(images)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
            if len(all_images) < 100:
                all_images.extend(images.cpu())
    
    import numpy as np
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Compute metrics
    metrics = compute_metrics(all_preds, all_labels)
    
    # Print report
    print_classification_report(all_preds, all_labels)
    
    # Generate visualizations
    create_results_summary(metrics, history, save_dir='reports')
    
    # Save confusion matrix
    plot_confusion_matrix(
        metrics['confusion_matrix'],
        save_path='reports/confusion_matrix.png'
    )
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Best Model: {args.output_dir}/best_model.pth")
    print(f"Test Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
