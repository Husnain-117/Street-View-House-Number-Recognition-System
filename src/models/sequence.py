"""
Sequence Recognition Models for SVHN
CRNN architecture for end-to-end house number recognition
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network for sequence recognition
    Architecture: CNN -> BiLSTM -> Linear -> CTC
    """
    
    def __init__(
        self,
        num_classes: int = 11,  # 0-9 + blank
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.5,
        input_height: int = 32
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        
        # CNN backbone
        self.cnn = nn.Sequential(
            # Layer 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32 -> 16
            
            # Layer 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16 -> 8
            
            # Layer 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Layer 4
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # 8 -> 4 (height only)
            
            # Layer 5
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            # Layer 6
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # 4 -> 2 (height only)
            
            # Layer 7
            nn.Conv2d(512, 512, kernel_size=2, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        
        # RNN layers
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output layer
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (B, C, H, W)
        
        Returns:
            Output logits (B, T, num_classes) where T is sequence length
        """
        # CNN features
        conv = self.cnn(x)  # (B, 512, 1, W')
        
        # Reshape for RNN: (B, W', 512)
        b, c, h, w = conv.size()
        conv = conv.squeeze(2)  # (B, 512, W')
        conv = conv.permute(0, 2, 1)  # (B, W', 512)
        
        # RNN
        rnn_out, _ = self.rnn(conv)  # (B, W', hidden*2)
        
        # Apply dropout and linear
        output = self.dropout(rnn_out)
        output = self.fc(output)  # (B, W', num_classes)
        
        return output
    
    def decode_greedy(self, output: torch.Tensor) -> list:
        """
        Greedy CTC decoding
        
        Args:
            output: Model output (B, T, num_classes)
        
        Returns:
            List of decoded strings
        """
        # Get predictions
        _, preds = output.max(2)  # (B, T)
        
        decoded = []
        for pred in preds:
            # Remove duplicates and blanks
            chars = []
            prev = -1
            for p in pred:
                p = p.item()
                if p != prev and p != 0:  # 0 is blank
                    chars.append(str(p - 1) if p > 0 else '')  # Adjust for blank
                prev = p
            decoded.append(''.join(chars))
        
        return decoded


class SequenceRecognizer(nn.Module):
    """
    Simple sequence recognizer using digit classifier + bounding boxes
    For baseline sequence recognition without CRNN
    """
    
    def __init__(self, digit_classifier: nn.Module, max_digits: int = 5):
        super().__init__()
        self.classifier = digit_classifier
        self.max_digits = max_digits
    
    def forward(self, digit_crops: torch.Tensor) -> torch.Tensor:
        """
        Classify a batch of digit crops
        
        Args:
            digit_crops: (B, N, C, H, W) where N is number of digits
        
        Returns:
            Predictions (B, N)
        """
        b, n, c, h, w = digit_crops.size()
        
        # Flatten batch and digit dimensions
        crops_flat = digit_crops.view(b * n, c, h, w)
        
        # Classify all crops
        logits = self.classifier(crops_flat)  # (B*N, 10)
        
        # Get predictions
        preds = logits.argmax(dim=1)  # (B*N,)
        
        # Reshape back
        preds = preds.view(b, n)
        
        return preds
    
    def predict_sequence(self, digit_crops: list) -> str:
        """
        Predict sequence from list of digit crops
        
        Args:
            digit_crops: List of PIL Images or tensors
        
        Returns:
            Predicted house number string
        """
        self.eval()
        
        with torch.no_grad():
            predictions = []
            for crop in digit_crops:
                if not isinstance(crop, torch.Tensor):
                    # Assume it needs transform
                    raise ValueError("Crops must be tensors")
                
                crop = crop.unsqueeze(0)  # Add batch dim
                logit = self.classifier(crop)
                pred = logit.argmax(dim=1).item()
                predictions.append(str(pred))
        
        return ''.join(predictions)


class CTCLoss(nn.Module):
    """
    CTC Loss wrapper with proper input formatting
    """
    
    def __init__(self, blank: int = 0, reduction: str = 'mean'):
        super().__init__()
        self.ctc = nn.CTCLoss(blank=blank, reduction=reduction, zero_infinity=True)
    
    def forward(
        self,
        log_probs: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute CTC loss
        
        Args:
            log_probs: (T, B, C) log probabilities
            targets: (sum(target_lengths),) concatenated targets
            input_lengths: (B,) length of each input sequence
            target_lengths: (B,) length of each target sequence
        
        Returns:
            CTC loss value
        """
        # Ensure log_probs are in correct format
        log_probs = log_probs.log_softmax(2)
        
        return self.ctc(log_probs, targets, input_lengths, target_lengths)


def compute_cer(predictions: list, targets: list) -> float:
    """
    Compute Character Error Rate
    
    Args:
        predictions: List of predicted strings
        targets: List of target strings
    
    Returns:
        CER value
    """
    total_chars = 0
    total_errors = 0
    
    for pred, target in zip(predictions, targets):
        # Levenshtein distance
        errors = levenshtein_distance(pred, target)
        total_errors += errors
        total_chars += len(target)
    
    return total_errors / max(total_chars, 1)


def compute_wer(predictions: list, targets: list) -> float:
    """
    Compute Word Error Rate (entire sequence match)
    
    Args:
        predictions: List of predicted strings
        targets: List of target strings
    
    Returns:
        WER value (fraction of sequences with any error)
    """
    errors = sum(1 for p, t in zip(predictions, targets) if p != t)
    return errors / len(targets)


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein (edit) distance between two strings"""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]
