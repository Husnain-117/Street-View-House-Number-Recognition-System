"""
SVHN Recognition Demo Application
Streamlit-based interactive demo
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.transforms import get_inference_transforms
import torch.nn.functional as F
import torch.nn as nn

# FastCNN model (same as in train_cpu.py)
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


# Page config
st.set_page_config(
    page_title="SVHN Recognition",
    page_icon="🏠",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .digit-large {
        font-size: 4rem;
        font-weight: bold;
        color: #28A745;
    }
    .confidence {
        font-size: 1.2rem;
        color: #666;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = FastCNN()
    
    # Try to load checkpoint
    checkpoint_path = Path(__file__).parent.parent / 'results' / 'best_model.pth'
    
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        st.sidebar.success(f"✓ Model loaded from checkpoint")
    else:
        st.sidebar.warning("⚠ No checkpoint found. Using random weights.")
    
    model = model.to(device)
    model.eval()
    
    return model, device


def predict_digit(model, image, device):
    """Predict digit from image"""
    transform = get_inference_transforms(image_size=32)
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Transform and predict
    tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1)
    
    # Get top 3 predictions
    top_probs, top_indices = probs.topk(3, dim=1)
    
    results = []
    for prob, idx in zip(top_probs[0], top_indices[0]):
        results.append({
            'digit': idx.item(),
            'confidence': prob.item()
        })
    
    return results


def main():
    st.markdown('<h1 class="main-header">🏠 Street View House Number Recognition</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <p style="text-align: center; color: #666; margin-bottom: 2rem;">
    Upload an image of a digit (0-9) to see the model's prediction.
    </p>
    """, unsafe_allow_html=True)
    
    # Load model
    model, device = load_model()
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    st.sidebar.markdown(f"**Device:** {device.upper()}")
    
    if device == 'cuda':
        st.sidebar.markdown(f"**GPU:** {torch.cuda.get_device_name(0)}")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Image")
        
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['png', 'jpg', 'jpeg', 'bmp'],
            help="Upload a cropped image of a single digit"
        )
        
        # Or use camera
        use_camera = st.checkbox("Or use camera")
        if use_camera:
            camera_image = st.camera_input("Take a photo")
            if camera_image:
                uploaded_file = camera_image
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
    
    with col2:
        st.subheader("🎯 Prediction")
        
        if uploaded_file is not None:
            # Make prediction
            with st.spinner("Analyzing..."):
                results = predict_digit(model, image, device)
            
            # Display main prediction
            main_pred = results[0]
            
            st.markdown(f"""
            <div class="prediction-box">
                <div class="digit-large">{main_pred['digit']}</div>
                <div class="confidence">Confidence: {main_pred['confidence']*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Display top 3
            st.markdown("### Top 3 Predictions")
            
            for i, pred in enumerate(results):
                confidence = pred['confidence'] * 100
                st.progress(confidence / 100)
                st.markdown(f"**Digit {pred['digit']}**: {confidence:.1f}%")
        else:
            st.info("👆 Upload an image to see predictions")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <p style="text-align: center; color: #999; font-size: 0.9rem;">
    Built with ❤️ for Hackathon | SVHN Dataset | PyTorch + Streamlit
    </p>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
