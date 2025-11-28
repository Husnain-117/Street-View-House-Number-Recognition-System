"""
Street Image Demo - Upload full street photos
Automatically detects and recognizes house numbers
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Street View House Number Recognition",
    page_icon="🏠",
    layout="wide"
)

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

@st.cache_resource
def load_model():
    """Load trained model"""
    try:
        model = FastCNN()
        checkpoint = torch.load('results/best_model.pth', map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model, True
    except:
        return None, False

def simple_digit_detection(image, grid_size=48):
    """Simple sliding window detection with improved parameters"""
    gray = np.array(image.convert('L'))
    height, width = gray.shape
    
    regions = []
    step = grid_size // 3  # Smaller step for better coverage
    
    for y in range(0, max(1, height - grid_size), step):
        for x in range(0, max(1, width - grid_size), step):
            region = gray[y:y+grid_size, x:x+grid_size]
            
            # More lenient criteria to catch all digits
            if region.std() > 15 and 30 < region.mean() < 220:
                regions.append({
                    'bbox': (x, y, x+grid_size, y+grid_size),
                    'image': image.crop((x, y, x+grid_size, y+grid_size)),
                    'x_center': x + grid_size // 2
                })
    
    return regions

def predict_digit(model, image):
    """Predict single digit"""
    img_resized = image.resize((32, 32))
    img_array = np.array(img_resized).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
    
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_digit = output.argmax(dim=1).item()
        confidence = probabilities.max().item()
    
    return predicted_digit, confidence

def process_street_image(image, model, min_confidence=0.7):
    """Process full street image with improved digit grouping"""
    # Detect regions
    regions = simple_digit_detection(image)
    
    # Predict each region
    all_predictions = []
    for region in regions:
        digit, confidence = predict_digit(model, region['image'])
        
        if confidence >= min_confidence:
            all_predictions.append({
                'digit': digit,
                'confidence': confidence,
                'bbox': region['bbox'],
                'x_center': region['x_center']
            })
    
    # Remove overlapping detections (keep highest confidence)
    predictions = []
    all_predictions.sort(key=lambda p: p['x_center'])
    
    for pred in all_predictions:
        # Check if this overlaps with existing predictions
        overlap = False
        for existing in predictions:
            x_diff = abs(pred['x_center'] - existing['x_center'])
            if x_diff < 30:  # If centers are too close, it's likely the same digit
                if pred['confidence'] > existing['confidence']:
                    predictions.remove(existing)
                    predictions.append(pred)
                overlap = True
                break
        
        if not overlap:
            predictions.append(pred)
    
    # Sort by x-coordinate for final sequence
    predictions.sort(key=lambda p: p['x_center'])
    
    # Extract house number
    if predictions:
        house_number = ''.join(str(p['digit']) for p in predictions)
        avg_confidence = np.mean([p['confidence'] for p in predictions])
    else:
        house_number = "No digits detected"
        avg_confidence = 0.0
    
    return house_number, predictions, avg_confidence

def visualize_detections(image, predictions):
    """Draw bounding boxes on image"""
    img_with_boxes = image.copy()
    draw = ImageDraw.Draw(img_with_boxes)
    
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    for pred in predictions:
        bbox = pred['bbox']
        draw.rectangle(bbox, outline='red', width=2)
        draw.text((bbox[0], bbox[1]-20), 
                 f"{pred['digit']}", 
                 fill='red', font=font)
    
    return img_with_boxes

def create_sample_digit(digit, size=64):
    """Create a sample digit image for demo"""
    img = Image.new('RGB', (size, size), color=(40, 40, 40))
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except:
        font = ImageFont.load_default()
    
    # Draw digit in center
    text = str(digit)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (size - text_width) // 2
    y = (size - text_height) // 2 - 5
    
    # Add some variation
    colors = [
        (255, 255, 255),  # White
        (255, 200, 100),  # Orange
        (100, 200, 255),  # Blue
        (255, 150, 150),  # Pink
        (150, 255, 150),  # Green
    ]
    color = colors[digit % len(colors)]
    draw.text((x, y), text, fill=color, font=font)
    
    return img

def predict_sample_digit(model, digit_value):
    """Create and predict a sample digit"""
    img = create_sample_digit(digit_value, size=64)
    img_resized = img.resize((32, 32))
    img_array = np.array(img_resized).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
    
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted = output.argmax(dim=1).item()
        confidence = probabilities.max().item()
        all_probs = probabilities[0].numpy()
    
    return img, predicted, confidence, all_probs

def main():
    st.markdown("# 🏠 Street View House Number Recognition")
    st.markdown("### Upload a street image to automatically detect and recognize house numbers")
    
    # Load model
    model, model_loaded = load_model()
    
    if not model_loaded:
        st.error("⚠️ Model not found. Please train the model first.")
        st.info("Run: `python train_cpu.py` to train the model")
        return
    
    st.success("✅ Model loaded successfully (89.22% accuracy)")
    
    # ============ SAMPLE DIGITS DEMO SECTION ============
    st.markdown("---")
    st.markdown("## 🔢 Quick Demo: Single Digit Recognition")
    st.markdown("Click any digit below to see the model's prediction:")
    
    # Create digit buttons in a row
    digit_cols = st.columns(10)
    
    for i, col in enumerate(digit_cols):
        with col:
            if st.button(f"{i}", key=f"digit_{i}", use_container_width=True):
                st.session_state.demo_digit = i
    
    # Show prediction result for selected digit
    if hasattr(st.session_state, 'demo_digit'):
        digit = st.session_state.demo_digit
        img, predicted, confidence, all_probs = predict_sample_digit(model, digit)
        
        demo_col1, demo_col2, demo_col3 = st.columns([1, 1, 2])
        
        with demo_col1:
            st.markdown("**Input Digit:**")
            st.image(img, width=100)
            st.caption(f"Digit: {digit}")
        
        with demo_col2:
            is_correct = predicted == digit
            color = "green" if is_correct else "red"
            icon = "✅" if is_correct else "❌"
            
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        padding: 15px; border-radius: 10px; text-align: center; color: white;">
                <h4>Prediction</h4>
                <div style="font-size: 2.5rem; font-weight: bold;">{predicted}</div>
                <p style="color: {color}; font-size: 1.2rem;">{icon} {confidence*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        
        with demo_col3:
            st.markdown("**Confidence Distribution:**")
            # Create bar chart data
            chart_data = {f"{i}": float(all_probs[i]) for i in range(10)}
            st.bar_chart(chart_data, height=150)
    
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        min_confidence = st.slider(
            "Confidence Threshold",
            min_value=0.3,
            max_value=0.95,
            value=0.7,
            step=0.05,
            help="Minimum confidence to accept a prediction"
        )
        
        st.markdown("## 📊 Model Stats")
        st.markdown("""
        - **Accuracy:** 89.22%
        - **Training Time:** 3.7 min
        - **Parameters:** 620K
        - **Inference:** ~50ms
        """)
        
        st.markdown("## 💡 Tips")
        st.info("""
        **For best results:**
        - Use clear, well-lit images
        - Ensure house numbers are visible
        - Crop to focus on the number area
        - Adjust confidence threshold if needed
        """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📤 Upload Street Image")
        
        uploaded_file = st.file_uploader(
            "Choose an image with house numbers",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a photo of a house with visible numbers"
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Process button
            if st.button("🔍 Detect & Recognize", type="primary"):
                with st.spinner("Processing image..."):
                    house_number, predictions, avg_confidence = process_street_image(
                        image, model, min_confidence
                    )
                    
                    st.session_state.house_number = house_number
                    st.session_state.predictions = predictions
                    st.session_state.avg_confidence = avg_confidence
                    st.session_state.processed_image = image
    
    with col2:
        st.markdown("### 🎯 Recognition Results")
        
        if hasattr(st.session_state, 'house_number'):
            house_number = st.session_state.house_number
            predictions = st.session_state.predictions
            avg_confidence = st.session_state.avg_confidence
            
            if predictions:
                # Show house number
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                            padding: 30px; border-radius: 15px; text-align: center; color: white;">
                    <h2>Detected House Number</h2>
                    <div style="font-size: 4rem; font-weight: bold; margin: 20px 0;">
                        {house_number}
                    </div>
                    <p>Average Confidence: {avg_confidence*100:.1f}%</p>
                    <p>Digits Detected: {len(predictions)}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Show detections
                st.markdown("#### 📍 Individual Digit Detections:")
                for i, pred in enumerate(predictions):
                    st.write(f"**Position {i+1}:** Digit {pred['digit']} (Confidence: {pred['confidence']*100:.1f}%)")
                
                # Visualize
                img_with_boxes = visualize_detections(st.session_state.processed_image, predictions)
                st.image(img_with_boxes, caption="Detected Regions", use_container_width=True)
                
            else:
                st.warning("❌ No digits detected with sufficient confidence")
                st.markdown("""
                **Suggestions:**
                - Lower the confidence threshold in sidebar
                - Ensure house numbers are clearly visible
                - Try a closer crop of the number area
                - Check image lighting and quality
                """)
        else:
            st.info("👆 Upload an image and click 'Detect & Recognize' to see results")
            
            # Show example
            st.markdown("#### 📋 How it works:")
            st.markdown("""
            1. **Upload** a street image with house numbers
            2. **Detection** finds potential digit regions
            3. **Recognition** classifies each digit (0-9)
            4. **Sequence** combines digits left-to-right
            5. **Result** displays the complete house number
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 20px;">
        <p><strong>🏆 Hackathon Project:</strong> Street View House Number Recognition</p>
        <p>89.22% Accuracy | 3.7 min Training | 620K Parameters | Real-time Inference</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
