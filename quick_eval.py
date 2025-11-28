"""
Quick Evaluation on Test Set
"""

import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from src.data.dataset import SVHNDataset
from src.data.transforms import get_val_transforms

# FastCNN model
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

def quick_eval():
    print("=" * 50)
    print("QUICK MODEL EVALUATION")
    print("=" * 50)
    
    # Load model
    model = FastCNN()
    checkpoint = torch.load('results/best_model.pth', map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load test data (small subset for speed)
    test_data = SVHNDataset('data/raw', 'test', get_val_transforms())
    
    # Test on first 1000 samples for speed
    n_samples = min(1000, len(test_data))
    
    correct = 0
    all_preds = []
    all_labels = []
    
    print(f"\nTesting on {n_samples} samples...")
    
    with torch.no_grad():
        for i in tqdm(range(n_samples)):
            image, label = test_data[i]
            
            # Predict
            output = model(image.unsqueeze(0))
            pred = output.argmax(dim=1).item()
            
            all_preds.append(pred)
            all_labels.append(label)
            
            if pred == label:
                correct += 1
    
    accuracy = correct / n_samples
    
    print(f"\n📊 Results on {n_samples} test samples:")
    print(f"Accuracy: {accuracy*100:.2f}%")
    
    # Per-digit accuracy
    print("\nPer-digit accuracy:")
    for digit in range(10):
        mask = np.array(all_labels) == digit
        if mask.sum() > 0:
            digit_acc = (np.array(all_preds)[mask] == digit).sum() / mask.sum()
            print(f"  Digit {digit}: {digit_acc*100:.1f}% ({mask.sum()} samples)")
    
    # Most confused pairs
    print("\nMost confused pairs:")
    confusion_count = {}
    for pred, true in zip(all_preds, all_labels):
        if pred != true:
            pair = (true, pred)
            confusion_count[pair] = confusion_count.get(pair, 0) + 1
    
    sorted_confusions = sorted(confusion_count.items(), key=lambda x: -x[1])[:5]
    for (true, pred), count in sorted_confusions:
        print(f"  {true} → {pred}: {count} times")
    
    print("\n✅ Evaluation complete!")

if __name__ == '__main__':
    quick_eval()
