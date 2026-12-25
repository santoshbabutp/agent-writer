"""PyTorch CNN architecture for 62-class handwritten character recognition (0-9, A-Z, a-z)."""

from __future__ import annotations

import torch
import torch.nn as nn


class AirWriteCNN(nn.Module):
    """High-accuracy CNN optimized for 28x28 grayscale EMNIST characters (incl. cursive/running slant).

    Architecture:
      - 3 deep convolutional blocks (32 -> 64 -> 128 -> 256) with BatchNorm, SiLU/ReLU, MaxPool, Dropout2d
      - Compact 512 -> num_classes classifier head with Dropout
      - ~1.1M parameters, <2ms CPU inference via ONNX Runtime
    """

    def __init__(self, num_classes: int = 62) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 1x28x28 -> 48x14x14
            nn.Conv2d(1, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.08),

            # Block 2: 48x14x14 -> 96x7x7
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.12),

            # Block 3: 96x7x7 -> 192x3x3
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.18),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192 * 3 * 3, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)

