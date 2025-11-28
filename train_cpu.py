"""
CPU-Optimized Fast Training for Hackathon
Uses smaller model and aggressive optimizations
"""

import sys
import torch
import torch.nn as nn
from pathlib import Path
import numpy as np
from tqdm import tqdm
import time

sys.path.insert(0, str(Path(__file__).parent))

from src.data.dataset import SVHNDataset
from src.data.transforms import get_train_transforms, get_val_transforms

# Simple, fast CNN model (lighter than ResNet)
class FastCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 10)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def train_cpu():
    print("=" * 60)
    print("CPU-OPTIMIZED TRAINING - HACKATHON MODE")
    print("=" * 60)
    
    # CPU optimizations
    torch.set_num_threads(8)  # Use all CPU cores
    
    # Smaller config for speed
    BATCH_SIZE = 128
    MAX_EPOCHS = 15
    TARGET_ACC = 0.88  # 88% is good for demo
    
    print(f"\n✓ Device: CPU (optimized)")
    print(f"✓ Threads: {torch.get_num_threads()}")
    
    # Load data with minimal augmentation
    print("\nLoading data...")
    train_transform = get_train_transforms(augmentation_level='light')
    val_transform = get_val_transforms()
    
    train_data = SVHNDataset('data/raw', 'train', train_transform)
    test_data = SVHNDataset('data/raw', 'test', val_transform)
    
    # Use 70% of data for faster training
    train_size = int(len(train_data) * 0.7)
    val_size = int(len(train_data) * 0.1)
    
    indices = torch.randperm(len(train_data))
    train_subset = torch.utils.data.Subset(train_data, indices[:train_size])
    val_subset = torch.utils.data.Subset(train_data, indices[train_size:train_size+val_size])
    
    train_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=False  # CPU mode
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_subset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=False
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_data, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=False
    )
    
    print(f"Train: {len(train_subset):,} | Val: {len(val_subset):,} | Test: {len(test_data):,}")
    
    # Lightweight model
    print("\nCreating lightweight CNN...")
    model = FastCNN()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,} (much lighter than ResNet!)")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=2, factor=0.5)
    
    print("\n" + "=" * 60)
    print("TRAINING START")
    print("=" * 60)
    
    best_acc = 0.0
    start_time = time.time()
    
    for epoch in range(MAX_EPOCHS):
        # TRAIN
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{MAX_EPOCHS}")
        for images, labels in pbar:
            optimizer.zero_grad()
            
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
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = val_correct / val_total
        
        elapsed = time.time() - start_time
        print(f"\nEpoch {epoch+1}: Train={train_acc*100:.2f}% | Val={val_acc*100:.2f}% | Time={elapsed/60:.1f}min")
        
        # Save best
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'accuracy': val_acc
            }, 'results/best_model.pth')
            print(f"✓ Saved! Best: {best_acc*100:.2f}%")
        
        scheduler.step(val_acc)
        
        # EARLY STOP
        if val_acc >= TARGET_ACC:
            print(f"\n🎉 TARGET REACHED! Val Acc: {val_acc*100:.2f}%")
            break
    
    # TEST
    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION")
    print("=" * 60)
    
    checkpoint = torch.load('results/best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    test_correct = 0
    test_total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.numpy())
            all_labels.extend(labels.numpy())
    
    test_acc = test_correct / test_total
    
    print("\n" + "=" * 60)
    print("✓ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Best Val Accuracy:  {best_acc*100:.2f}%")
    print(f"Test Accuracy:      {test_acc*100:.2f}%")
    print(f"Training Time:      {(time.time()-start_time)/60:.1f} minutes")
    print(f"Model saved:        results/best_model.pth")
    print("=" * 60)
    
    # Save results
    with open('results/results.txt', 'w') as f:
        f.write("SVHN Digit Classifier - Hackathon Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Validation Accuracy: {best_acc*100:.2f}%\n")
        f.write(f"Test Accuracy:       {test_acc*100:.2f}%\n")
        f.write(f"Training Time:       {(time.time()-start_time)/60:.1f} min\n\n")
        f.write("Per-Digit Accuracy:\n")
        for i in range(10):
            mask = np.array(all_labels) == i
            if mask.sum() > 0:
                acc = (np.array(all_preds)[mask] == i).sum() / mask.sum()
                f.write(f"  Digit {i}: {acc*100:.1f}%\n")
    
    # Quick confusion matrix
    try:
        from sklearn.metrics import confusion_matrix
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        cm = confusion_matrix(all_labels, all_preds)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': 'Count'})
        plt.title(f'Confusion Matrix - Test Accuracy: {test_acc*100:.1f}%', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=150)
        print("\n✓ Confusion matrix saved to results/confusion_matrix.png")
    except Exception as e:
        print(f"Could not save confusion matrix: {e}")
    
    print("\n🎉 ALL DONE! Model ready for demo!")
    print("\nNext steps:")
    print("  1. Check results/results.txt for detailed metrics")
    print("  2. View results/confusion_matrix.png")
    print("  3. Run demo: streamlit run app/demo.py")

if __name__ == '__main__':
    train_cpu()
