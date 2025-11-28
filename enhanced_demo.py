"""
Enhanced SVHN Demo - Professional UI for Hackathon Judges
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from src.data.transforms import get_val_transforms
    import torch.nn.functional as F
except:
    pass

# Page config
st.set_page_config(
    page_title="SVHN Recognition - Hackathon Demo",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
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

# Enhanced CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #2E86AB, #A23B72);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        color: white;
        margin: 20px 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }
    .digit-display {
        font-size: 5rem;
        font-weight: bold;
        margin: 20px 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    .confidence-bar {
        background-color: rgba(255,255,255,0.3);
        border-radius: 10px;
        padding: 10px;
        margin: 10px 0;
    }
    .stats-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        margin: 10px 0;
        text-align: center;
    }
    .accuracy-good { color: #28a745; font-weight: bold; }
    .accuracy-medium { color: #ffc107; font-weight: bold; }
    .accuracy-poor { color: #dc3545; font-weight: bold; }
    .upload-section {
        border: 3px dashed #2E86AB;
        border-radius: 20px;
        padding: 30px;
        text-align: center;
        background: linear-gradient(135deg, #f8f9ff 0%, #e8f4fd 100%);
        margin: 20px 0;
    }
    .sample-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(100px, 1fr));
        gap: 15px;
        margin: 20px 0;
    }
    .sample-item {
        background: white;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        cursor: pointer;
        transition: transform 0.3s ease;
    }
    .sample-item:hover {
        transform: translateY(-5px);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model"""
    try:
        model = FastCNN()
        checkpoint_path = Path(__file__).parent / 'results' / 'best_model.pth'
        
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            return model, True, checkpoint.get('accuracy', 0.89)
        else:
            return model, False, 0.0
    except Exception as e:
        return None, False, 0.0

def create_sample_digit(digit, size=(64, 64)):
    """Create a sample digit image"""
    img = Image.new('RGB', size, 'white')
    draw = ImageDraw.Draw(img)
    
    # Try to use a font, fallback to default
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except:
        font = ImageFont.load_default()
    
    # Draw the digit
    bbox = draw.textbbox((0, 0), str(digit), font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    x = (size[0] - text_width) // 2
    y = (size[1] - text_height) // 2
    
    draw.text((x, y), str(digit), fill='black', font=font)
    
    return img

def predict_digit(model, image):
    """Predict digit from image"""
    if model is None:
        return None, None
    
    try:
        # Ensure image is RGB and 32x32
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image = image.resize((32, 32))
        
        # Convert to tensor
        img_array = np.array(image).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
        
        # Predict
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
            
        return outputs[0].numpy(), probabilities[0].numpy()
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None

def create_confidence_chart(probabilities):
    """Create a confidence chart"""
    if probabilities is None:
        return None
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    digits = list(range(10))
    colors = plt.cm.viridis(probabilities)
    
    bars = ax.bar(digits, probabilities * 100, color=colors, edgecolor='white', linewidth=2)
    
    # Add value labels on bars
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{prob*100:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    ax.set_xlabel('Digit', fontsize=12, fontweight='bold')
    ax.set_ylabel('Confidence (%)', fontsize=12, fontweight='bold')
    ax.set_title('Prediction Confidence by Digit', fontsize=14, fontweight='bold')
    ax.set_xticks(digits)
    ax.set_ylim(0, max(probabilities * 100) * 1.2)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">🏠 SVHN Digit Recognition</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">🚀 <strong>Hackathon Project:</strong> Street View House Number Recognition | <strong>89.22% Test Accuracy</strong></p>', unsafe_allow_html=True)
    
    # Load model
    model, model_loaded, accuracy = load_model()
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📊 Project Stats")
        
        if model_loaded:
            st.success("✅ Model Loaded Successfully")
        else:
            st.warning("⚠️ Model not found - Demo mode")
        
        # Stats cards
        st.markdown(f"""
        <div class="stats-card">
            <h3>🎯 Test Accuracy</h3>
            <h2>{accuracy*100:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="stats-card">
            <h3>⚡ Training Time</h3>
            <h2>3.7 min</h2>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="stats-card">
            <h3>🧠 Model Size</h3>
            <h2>620K params</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Per-digit accuracy
        st.markdown("### 📈 Per-Digit Performance")
        digit_accs = [82.7, 94.5, 91.4, 89.1, 93.0, 90.1, 83.7, 91.0, 73.5, 87.5]
        
        for i, acc in enumerate(digit_accs):
            if acc >= 90:
                css_class = "accuracy-good"
                icon = "🟢"
            elif acc >= 85:
                css_class = "accuracy-medium"
                icon = "🟡"
            else:
                css_class = "accuracy-poor"
                icon = "🔴"
            
            st.markdown(f'{icon} **Digit {i}:** <span class="{css_class}">{acc}%</span>', unsafe_allow_html=True)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📤 Upload or Test with Samples")
        
        # Upload section
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "🖼️ Choose a digit image (0-9)",
            type=['png', 'jpg', 'jpeg', 'bmp'],
            help="Upload a clear image of a single digit"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Sample digits section
        st.markdown("### 🎯 Or Click These Sample Digits:")
        
        # Create sample digit buttons
        cols = st.columns(5)
        selected_digit = None
        
        for i in range(10):
            with cols[i % 5]:
                if i == 5:  # New row
                    cols = st.columns(5)
                
                sample_img = create_sample_digit(i)
                
                if st.button(f"Test {i}", key=f"digit_{i}", use_container_width=True):
                    selected_digit = i
                    st.session_state.selected_sample = sample_img
        
        # Display uploaded or selected image
        test_image = None
        if uploaded_file is not None:
            test_image = Image.open(uploaded_file)
            st.image(test_image, caption="📁 Uploaded Image", width=200)
        elif hasattr(st.session_state, 'selected_sample'):
            test_image = st.session_state.selected_sample
            st.image(test_image, caption=f"🎯 Sample Digit", width=200)
    
    with col2:
        st.markdown("### 🤖 Prediction Results")
        
        if test_image is not None and model_loaded:
            # Make prediction
            logits, probabilities = predict_digit(model, test_image)
            
            if probabilities is not None:
                predicted_digit = np.argmax(probabilities)
                confidence = probabilities[predicted_digit] * 100
                
                # Prediction card
                st.markdown(f"""
                <div class="prediction-card">
                    <h3>🎯 Predicted Digit</h3>
                    <div class="digit-display">{predicted_digit}</div>
                    <div class="confidence-bar">
                        <strong>Confidence: {confidence:.1f}%</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Top 3 predictions
                top3_indices = np.argsort(probabilities)[-3:][::-1]
                
                st.markdown("#### 🏆 Top 3 Predictions:")
                for i, idx in enumerate(top3_indices):
                    prob = probabilities[idx] * 100
                    medal = ["🥇", "🥈", "🥉"][i]
                    st.markdown(f"{medal} **Digit {idx}**: {prob:.1f}%")
                
                # Confidence chart
                fig = create_confidence_chart(probabilities)
                if fig:
                    st.pyplot(fig)
                    plt.close()
        
        elif test_image is not None:
            st.info("🔄 Model not loaded - showing demo interface")
            st.markdown("""
            <div class="prediction-card">
                <h3>🎯 Demo Mode</h3>
                <div class="digit-display">?</div>
                <div class="confidence-bar">
                    <strong>Upload working in demo mode</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        else:
            # Show project info
            st.markdown("""
            <div class="prediction-card">
                <h3>🚀 Ready for Prediction!</h3>
                <p>Upload an image or click a sample digit to test our model</p>
                <div style="margin: 20px 0;">
                    <strong>Model Architecture:</strong> FastCNN<br>
                    <strong>Dataset:</strong> SVHN (73K+ images)<br>
                    <strong>Training:</strong> CPU-optimized
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 20px;">
        <h4>🏆 Hackathon Achievement Summary</h4>
        <div style="display: flex; justify-content: space-around; margin: 20px 0;">
            <div><strong>89.22%</strong><br>Test Accuracy</div>
            <div><strong>3.7 min</strong><br>Training Time</div>
            <div><strong>620K</strong><br>Parameters</div>
            <div><strong>Real-time</strong><br>Inference</div>
        </div>
        <p style="color: #666;">
            🔗 <strong>Tech Stack:</strong> PyTorch • Streamlit • SVHN Dataset • Custom CNN Architecture
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
