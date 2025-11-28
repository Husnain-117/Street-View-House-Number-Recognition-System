"""
Quick Training Script for SVHN
Optimized for hackathon - fast iteration
"""

import sys
import torch
import torch.nn as nn
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.dataset import SVHNDataset, create_data_loaders
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.classifier import create_resnet_classifier, get_model_summary
from src.training.trainer import Trainer, create_optimizer, create_scheduler
from src.training.metrics import compute_metrics, print_classification_report
from src.visualization.plots import create_results_summary
import numpy as np

def main():
    print("=" * 60)
    print("SVHN DIGIT CLASSIFIER - QUICK TRAINING")
    print("=" * 60)
    
    # Config
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    BATCH_SIZE = 128
    EPOCHS = 20  # Reduced for faster training
    LR = 0.001
    
    print(f"\n✓ Device: {DEVICE}")
    if DEVICE == 'cuda':
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✓ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Check data
    data_path = Path('data/raw/train_32x32.mat')
    if not data_path.exists():
        print("\n✗ Data not found! Run download_simple.py first.")
        return
    
    print(f"\n✓ Data found: {data_path}")
    
    # Transforms
    print("\nSetting up data pipeline...")
    train_transform = get_train_transforms(augmentation_level='medium')
    val_transform = get_val_transforms()
    
    # Data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir='data/raw',
        batch_size=BATCH_SIZE,
        num_workers=4,
        train_transform=train_transform,
        val_transform=val_transform,
        val_split=0.1
    )
    
    # Model
    print("\nCreating ResNet-18 model...")
    model = create_resnet_classifier(
        num_classes=10,
        pretrained=True,
        model_name='resnet18',
        dropout=0.5
    )
    
    get_model_summary(model)
    
    # Training components
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(model, optimizer_name='adamw', lr=LR)
    scheduler = create_scheduler(optimizer, scheduler_name='cosine', epochs=EPOCHS)
    
    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=DEVICE,
        use_amp=True if DEVICE == 'cuda' else False,
        checkpoint_dir='results',
        experiment_name='svhn_quick'
    )
    
    # Train
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    
    history = trainer.train(
        epochs=EPOCHS,
        early_stopping_patience=7,
        save_best=True
    )
    
    # Evaluate
    print("\n" + "=" * 60)
    print("EVALUATING ON TEST SET")
    print("=" * 60)
    
    trainer.load_checkpoint('best_model.pth')
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Metrics
    metrics = compute_metrics(all_preds, all_labels)
    print_classification_report(all_preds, all_labels)
    
    # Save results
    create_results_summary(metrics, history, save_dir='reports')
    
    print("\n" + "=" * 60)
    print("✓ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Test Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"Macro F1:      {metrics['macro_f1']:.4f}")
    print(f"Best Model:    results/best_model.pth")
    print(f"Reports:       reports/")
    print("=" * 60)

if __name__ == '__main__':
    main()
