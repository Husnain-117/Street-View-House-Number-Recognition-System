"""
Complete Street Image House Number Prediction
Handles full street photos with house numbers
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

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

def load_model(checkpoint_path='results/best_model.pth'):
    """Load trained model"""
    model = FastCNN()
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

def simple_digit_detection(image):
    """
    Simple digit detection using image processing
    Returns potential digit regions
    """
    # Convert to grayscale
    gray = np.array(image.convert('L'))
    
    # Simple thresholding to find dark regions (potential digits)
    threshold = gray.mean()
    binary = (gray < threshold).astype(np.uint8) * 255
    
    # Find contiguous regions (simplified approach)
    # For demo, we'll create a sliding window approach
    height, width = gray.shape
    
    # Look for digit-sized regions
    regions = []
    window_sizes = [(32, 32), (48, 48), (64, 64)]
    
    for win_h, win_w in window_sizes:
        for y in range(0, height - win_h, win_h // 2):
            for x in range(0, width - win_w, win_w // 2):
                # Extract region
                region = gray[y:y+win_h, x:x+win_w]
                
                # Check if region has digit-like characteristics
                # (has dark pixels, reasonable variance)
                if region.std() > 20 and region.mean() < 200:
                    regions.append({
                        'bbox': (x, y, x+win_w, y+win_h),
                        'image': image.crop((x, y, x+win_w, y+win_h))
                    })
    
    return regions

def predict_digit(model, image):
    """Predict single digit from image"""
    # Resize to 32x32
    img_resized = image.resize((32, 32))
    
    # Convert to tensor
    img_array = np.array(img_resized).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
    
    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_digit = output.argmax(dim=1).item()
        confidence = probabilities.max().item()
    
    return predicted_digit, confidence

def predict_street_image(image_path, model, min_confidence=0.6):
    """
    Complete pipeline: detect and recognize house numbers
    """
    print("=" * 60)
    print("STREET IMAGE HOUSE NUMBER PREDICTION")
    print("=" * 60)
    
    # Load image
    print(f"\n1. Loading image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    print(f"   Image size: {image.size}")
    
    # Detect potential digit regions
    print("\n2. Detecting potential digit regions...")
    regions = simple_digit_detection(image)
    print(f"   Found {len(regions)} potential regions")
    
    # Predict each region
    print("\n3. Recognizing digits...")
    predictions = []
    
    for i, region in enumerate(regions):
        digit, confidence = predict_digit(model, region['image'])
        
        if confidence >= min_confidence:
            predictions.append({
                'digit': digit,
                'confidence': confidence,
                'bbox': region['bbox']
            })
            print(f"   Region {i+1}: Digit {digit} (confidence: {confidence*100:.1f}%)")
    
    # Sort by x-coordinate (left to right)
    predictions.sort(key=lambda p: p['bbox'][0])
    
    # Extract house number
    if predictions:
        house_number = ''.join(str(p['digit']) for p in predictions)
        avg_confidence = np.mean([p['confidence'] for p in predictions])
        
        print(f"\n4. Results:")
        print(f"   House Number: {house_number}")
        print(f"   Average Confidence: {avg_confidence*100:.1f}%")
        print(f"   Digits Found: {len(predictions)}")
    else:
        house_number = "No digits detected"
        avg_confidence = 0.0
        print(f"\n4. No confident predictions found")
        print(f"   Try adjusting min_confidence or image quality")
    
    return house_number, predictions, image

def visualize_results(image, predictions, house_number, save_path='prediction_result.png'):
    """Visualize detection and recognition results"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Original image with bounding boxes
    img_with_boxes = image.copy()
    draw = ImageDraw.Draw(img_with_boxes)
    
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    for pred in predictions:
        bbox = pred['bbox']
        # Draw rectangle
        draw.rectangle(bbox, outline='red', width=3)
        # Draw digit label
        draw.text((bbox[0], bbox[1]-25), 
                 f"{pred['digit']} ({pred['confidence']*100:.0f}%)", 
                 fill='red', font=font)
    
    ax1.imshow(img_with_boxes)
    ax1.set_title('Detected Digits', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # Recognized house number
    ax2.text(0.5, 0.5, house_number, 
            fontsize=80, fontweight='bold',
            ha='center', va='center',
            color='darkblue')
    ax2.text(0.5, 0.3, 'Predicted House Number', 
            fontsize=16, ha='center', va='center')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n5. Visualization saved to: {save_path}")
    
    return fig

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict house numbers from street images')
    parser.add_argument('image', type=str, help='Path to street image')
    parser.add_argument('--model', type=str, default='results/best_model.pth',
                       help='Path to trained model')
    parser.add_argument('--confidence', type=float, default=0.6,
                       help='Minimum confidence threshold')
    parser.add_argument('--output', type=str, default='prediction_result.png',
                       help='Output visualization path')
    
    args = parser.parse_args()
    
    # Load model
    print("Loading model...")
    model = load_model(args.model)
    print("✓ Model loaded successfully")
    
    # Predict
    house_number, predictions, image = predict_street_image(
        args.image, model, args.confidence
    )
    
    # Visualize
    if predictions:
        visualize_results(image, predictions, house_number, args.output)
        print("\n" + "=" * 60)
        print("PREDICTION COMPLETE!")
        print("=" * 60)
        print(f"House Number: {house_number}")
        print(f"Output: {args.output}")
    else:
        print("\n" + "=" * 60)
        print("NO DIGITS DETECTED")
        print("=" * 60)
        print("Suggestions:")
        print("  - Ensure image contains visible house numbers")
        print("  - Try lower confidence threshold (--confidence 0.4)")
        print("  - Check image quality and lighting")

if __name__ == '__main__':
    main()
