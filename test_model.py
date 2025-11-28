"""
Quick Model Testing Script
"""

import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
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

def test_model():
    print("Loading model...")
    
    # Load model
    model = FastCNN()
    checkpoint = torch.load('results/best_model.pth', map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded (accuracy: {checkpoint['accuracy']*100:.2f}%)")
    
    # Test with random input
    print("\nTesting with random input...")
    transform = get_val_transforms()
    
    # Create a random 32x32 RGB image
    random_img = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
    
    # Transform and predict
    input_tensor = transform(random_img).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        prediction = output.argmax(dim=1).item()
        confidence = probabilities.max().item()
    
    print(f"Random image prediction: {prediction} (confidence: {confidence*100:.1f}%)")
    
    # Show top 3 predictions
    top3_probs, top3_indices = probabilities.topk(3, dim=1)
    print("\nTop 3 predictions:")
    for i in range(3):
        digit = top3_indices[0][i].item()
        prob = top3_probs[0][i].item()
        print(f"  {i+1}. Digit {digit}: {prob*100:.1f}%")
    
    print("\n✅ Model test complete!")
    print("\nTo test with real images:")
    print("1. Go to http://localhost:8504")
    print("2. Upload digit images")
    print("3. Or create test images and run: python test_model.py <image_path>")

if __name__ == '__main__':
    test_model()
