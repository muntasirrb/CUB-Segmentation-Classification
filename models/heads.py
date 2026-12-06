# models/heads.py
"""Classification head attached to the encoder's bottleneck."""
import torch.nn as nn


class ClassifierHead(nn.Module):
    """[B, C, h, w] feature map -> global average pool -> dropout -> FC -> [B, num_classes] logits."""
    def __init__(self, in_ch, num_classes, hidden=512, dropout=0.5):
        super().__init__()
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),      # [B, C, 1, 1], works for any input size
            nn.Flatten(),                 # [B, C]
            nn.Dropout(dropout),
            nn.Linear(in_ch, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.head(x)