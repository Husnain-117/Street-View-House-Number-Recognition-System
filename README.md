# Street View House Number Recognition System

**Hackathon Challenge**: Advanced Computer Vision Pipeline for SVHN Dataset

## 🎯 Project Overview

This project implements a complete pipeline for detecting, recognizing, and analyzing house numbers from Google Street View images using deep learning.

## 🏗️ Architecture

```
Phase 1: Core MVP ✅
├── Data Ingestion & Preprocessing
├── Digit Classification (ResNet-18)
└── Baseline Metrics & Visualizations

Phase 2: Advanced Features 🚧
├── Sequence Recognition (CRNN + CTC)
├── Detection & Localization
└── Error Analysis

Phase 3: Production Ready 📦
├── Demo Application
├── Transfer Learning
└── Executive Report
```

## 📊 Dataset

- **Source**: SVHN (Street View House Numbers)
- **Classes**: 10 (digits 0-9)
- **Formats**: 
  - Format 2: Cropped single digits (32x32)
  - Format 1: Full images with bounding boxes

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download SVHN dataset
python scripts/download_data.py

# Train digit classifier
python scripts/train_classifier.py --epochs 30 --batch-size 128

# Run evaluation
python scripts/evaluate.py --checkpoint results/best_model.pth

# Launch demo app
streamlit run app/demo.py
```

## 📁 Project Structure

```
Street View/
├── data/                    # Dataset storage
│   ├── raw/                # Original SVHN data
│   └── processed/          # Preprocessed datasets
├── src/
│   ├── data/               # Dataset loaders & transforms
│   ├── models/             # Model architectures
│   ├── training/           # Training loops & metrics
│   ├── inference/          # Prediction pipelines
│   └── visualization/      # Plotting utilities
├── scripts/                # Executable scripts
├── notebooks/              # Jupyter notebooks
├── app/                    # Demo application
├── results/                # Trained models & metrics
└── reports/                # Visualizations & summary
```

## 🔧 Hardware Requirements

- **GPU**: RTX 4050 (6GB VRAM)
- **RAM**: 8GB+ recommended
- **Storage**: ~2GB for dataset

## 📈 Performance Metrics

- Accuracy: TBD
- Per-class F1-Score: TBD
- Sequence CER: TBD
- Sequence WER: TBD

## 🎨 Key Features

- ✅ GPU-accelerated training (CUDA)
- ✅ Advanced data augmentation
- ✅ Mixed precision training (AMP)
- ✅ TensorBoard logging
- ✅ Confusion matrix visualization
- ✅ Real-time inference demo

## 👥 Authors

Hackathon Team - Nov 2025
