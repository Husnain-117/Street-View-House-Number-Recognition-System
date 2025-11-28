"""
FAST TRAINING - Optimized for Hackathon
Stops when accuracy reaches 90%+ (good enough for demo)
"""

import sys
import torch
import torch.nn as nn
from pathlib import Path
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.data.dataset import SVHNDataset
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.classifier import create_resnet_classifier

def train_fast():
    print("=" * 60)
    print("FAST SVHN TRAINING - HACKATHON MODE")
    print("=" * 60)
    
    # Config
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    BATCH_SIZE = 256  # Larger for speed
    MAX_EPOCHS = 10   # Fewer epochs
    TARGET_ACC = 0.90 # Stop at 90% accuracy
    
    print(f"\n✓ Device: {DEVICE}")
    if DEVICE == 'cuda':
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    
    # Quick data loading
    print("\nLoading data...")
    train_transform = get_train_transforms(augmentation_level='light')  # Light aug for speed
    val_transform = get_val_transforms()
    
    train_data = SVHNDataset('data/raw', 'train', train_transform)
    test_data = SVHNDataset('data/raw', 'test', val_transform)
    
    # Use subset for faster training
    train_size = int(len(train_data) * 0.8)  # Use 80% of train data
    val_size = len(train_data) - train_size
    
    train_subset, val_subset = torch.utils.data.random_split(
        train_data, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_subset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_data, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True
    )
    
    print(f"Train: {len(train_subset):,} | Val: {len(val_subset):,} | Test: {len(test_data):,}")
    
    # Model - small and fast
    print("\nCreating model...")
    model = create_resnet_classifier(num_classes=10, pretrained=True, model_name='resnet18')
    model = model.to(DEVICE)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    
    # Mixed precision for speed
    scaler = torch.cuda.amp.GradScaler() if DEVICE == 'cuda' else None
    
    print("\n" + "=" * 60)
    print("TRAINING START")
    print("=" * 60)
    
    best_acc = 0.0
    
    for epoch in range(MAX_EPOCHS):
        # TRAIN
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{MAX_EPOCHS}")
        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            if scaler:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.3f}',
                'acc': f'{100.*correct/total:.1f}%'
            })
        
        train_acc = correct / total
        
        # VALIDATE
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = val_correct / val_total
        
        print(f"\nEpoch {epoch+1}: Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")
        
        # Save best
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'accuracy': val_acc
            }, 'results/best_model.pth')
            print(f"✓ Saved! Best: {best_acc*100:.2f}%")
        
        # EARLY STOP if target reached
        if val_acc >= TARGET_ACC:
            print(f"\n🎉 TARGET REACHED! Val Acc: {val_acc*100:.2f}%")
            break
        
        scheduler.step()
    
    # TEST EVALUATION
    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION")
    print("=" * 60)
    
    # Load best model
    checkpoint = torch.load('results/best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    test_correct = 0
    test_total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            test_total += labels.size(0)
            test_correct += predicted.eq(labels.cpu()).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    test_acc = test_correct / test_total
    
    # Quick confusion matrix
    from sklearn.metrics import confusion_matrix, classification_report
    cm = confusion_matrix(all_labels, all_preds)
    
    print("\n" + "=" * 60)
    print("✓ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Best Val Accuracy:  {best_acc*100:.2f}%")
    print(f"Test Accuracy:      {test_acc*100:.2f}%")
    print(f"Model saved:        results/best_model.pth")
    print("=" * 60)
    
    # Save quick report
    with open('results/quick_results.txt', 'w') as f:
        f.write("SVHN Classifier Results\n")
        f.write("=" * 40 + "\n")
        f.write(f"Validation Accuracy: {best_acc*100:.2f}%\n")
        f.write(f"Test Accuracy: {test_acc*100:.2f}%\n")
        f.write("\nPer-Digit Accuracy:\n")
        for i in range(10):
            mask = np.array(all_labels) == i
            if mask.sum() > 0:
                acc = (np.array(all_preds)[mask] == i).sum() / mask.sum()
                f.write(f"  Digit {i}: {acc*100:.1f}%\n")
    
    print("\nResults saved to results/quick_results.txt")
    
    # Quick visualization
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix (Test Acc: {test_acc*100:.1f}%)')
        plt.ylabel('True')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=150)
        print("Confusion matrix saved to results/confusion_matrix.png")
    except:
        pass
    
    print("\n🎉 ALL DONE! Ready for demo!")

if __name__ == '__main__':
    train_fast()
