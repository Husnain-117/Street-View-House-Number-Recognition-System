"""
Evaluate trained model on SVHN test set
Generate comprehensive metrics and visualizations
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import SVHNDataset
from src.data.transforms import get_val_transforms
from src.models.classifier import create_resnet_classifier, DigitClassifier
from src.training.metrics import (
    compute_metrics,
    print_classification_report,
    analyze_confusion_pairs,
    compute_per_class_accuracy
)
from src.visualization.plots import (
    plot_confusion_matrix,
    plot_per_class_metrics,
    plot_error_analysis,
    plot_sample_predictions
)


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate SVHN Classifier')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data-dir', type=str, default='data/raw',
                       help='Path to SVHN data')
    parser.add_argument('--model', type=str, default='resnet18',
                       choices=['custom', 'resnet18', 'resnet34'],
                       help='Model architecture')
    parser.add_argument('--batch-size', type=int, default=256,
                       help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--output-dir', type=str, default='reports',
                       help='Directory to save results')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("SVHN Model Evaluation")
    print("=" * 60)
    
    # Setup device
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("\nLoading model...")
    if args.model == 'custom':
        model = DigitClassifier(num_classes=10)
    else:
        model = create_resnet_classifier(
            num_classes=10,
            pretrained=False,
            model_name=args.model
        )
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"Best validation accuracy: {checkpoint.get('best_val_acc', 0)*100:.2f}%")
    
    # Load test data
    print("\nLoading test data...")
    transform = get_val_transforms(image_size=32, use_imagenet_stats=True)
    test_dataset = SVHNDataset(args.data_dir, split='test', transform=transform)
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Test samples: {len(test_dataset):,}")
    
    # Evaluate
    print("\nEvaluating...")
    all_preds = []
    all_labels = []
    all_probs = []
    all_images = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            
            # Store some images for visualization
            if len(all_images) < 200:
                all_images.extend(images.cpu())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    metrics = compute_metrics(all_preds, all_labels)
    
    # Print classification report
    print_classification_report(all_preds, all_labels)
    
    # Per-class accuracy
    print("\nPer-Class Accuracy:")
    per_class_acc = compute_per_class_accuracy(all_preds, all_labels)
    for i, acc in enumerate(per_class_acc):
        print(f"  Digit {i}: {acc*100:.2f}%")
    
    # Analyze confusion pairs
    confusion_pairs = analyze_confusion_pairs(all_preds, all_labels)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # 1. Confusion matrix
    plot_confusion_matrix(
        metrics['confusion_matrix'],
        title="Test Set Confusion Matrix",
        save_path=f"{args.output_dir}/test_confusion_matrix.png"
    )
    
    # 2. Per-class metrics
    plot_per_class_metrics(
        metrics,
        save_path=f"{args.output_dir}/test_per_class_metrics.png"
    )
    
    # 3. Error analysis
    if confusion_pairs:
        plot_error_analysis(
            confusion_pairs,
            save_path=f"{args.output_dir}/error_analysis.png"
        )
    
    # 4. Sample predictions
    # Get correct and incorrect samples
    correct_mask = all_preds == all_labels
    incorrect_mask = ~correct_mask
    
    # Show some correct predictions
    correct_indices = np.where(correct_mask)[0][:16]
    if len(correct_indices) > 0:
        correct_images = torch.stack([all_images[i] for i in correct_indices])
        correct_preds = all_preds[correct_indices]
        correct_labels = all_labels[correct_indices]
        correct_confs = all_probs[correct_indices].max(axis=1)
        
        plot_sample_predictions(
            correct_images,
            correct_preds,
            correct_labels,
            correct_confs,
            title="Correct Predictions",
            save_path=f"{args.output_dir}/correct_predictions.png"
        )
    
    # Show incorrect predictions
    incorrect_indices = np.where(incorrect_mask)[0][:16]
    if len(incorrect_indices) > 0:
        incorrect_images = torch.stack([all_images[i] for i in incorrect_indices])
        incorrect_preds = all_preds[incorrect_indices]
        incorrect_labels = all_labels[incorrect_indices]
        incorrect_confs = all_probs[incorrect_indices].max(axis=1)
        
        plot_sample_predictions(
            incorrect_images,
            incorrect_preds,
            incorrect_labels,
            incorrect_confs,
            title="Incorrect Predictions",
            save_path=f"{args.output_dir}/incorrect_predictions.png"
        )
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Test Accuracy:        {metrics['accuracy']*100:.2f}%")
    print(f"Macro Precision:      {metrics['macro_precision']:.4f}")
    print(f"Macro Recall:         {metrics['macro_recall']:.4f}")
    print(f"Macro F1-Score:       {metrics['macro_f1']:.4f}")
    print(f"Weighted F1-Score:    {metrics['weighted_f1']:.4f}")
    print("=" * 60)
    print(f"\nResults saved to: {args.output_dir}/")
    
    # Save metrics to file
    with open(f"{args.output_dir}/metrics.txt", 'w') as f:
        f.write("SVHN Classifier Evaluation Results\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Test Accuracy: {metrics['accuracy']*100:.2f}%\n")
        f.write(f"Macro F1-Score: {metrics['macro_f1']:.4f}\n")
        f.write(f"Weighted F1-Score: {metrics['weighted_f1']:.4f}\n\n")
        f.write("Per-Class Metrics:\n")
        for i in range(10):
            f.write(f"  Digit {i}: P={metrics['precision'][i]:.3f}, "
                   f"R={metrics['recall'][i]:.3f}, F1={metrics['f1'][i]:.3f}\n")


if __name__ == '__main__':
    main()
