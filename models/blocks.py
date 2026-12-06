# models/blocks.py
"""Reusable layers: DoubleConv, Down, Up (with an optional attention gate), AttentionGate."""
import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """(Conv 3x3 -> BN -> ReLU) x 2. The basic unit of every U-Net level."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class Down(nn.Module):
    """Encoder step: MaxPool halves H and W, then DoubleConv changes the channels."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.block(x)

class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018).
    g = gating signal from the decoder (coarse, knows WHAT to look for)
    x = skip connection from the encoder (fine, knows WHERE things are)
    Output = x * alpha, where alpha in [0,1] is a per-pixel weight."""
    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(g_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.W_x = nn.Sequential(nn.Conv2d(x_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        alpha = self.psi(self.relu(self.W_g(g) + self.W_x(x)))   # [B,1,H,W]
        return x * alpha, alpha


class Up(nn.Module):
    """Decoder step: upsample x2, (optionally) gate the skip, concat, DoubleConv."""
    def __init__(self, in_ch, out_ch, attention=False):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        skip_ch = in_ch // 2
        self.gate = AttentionGate(in_ch // 2, skip_ch, skip_ch // 2) if attention else None
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)
        self.last_alpha = None            # stored for visualizing attention maps

    def forward(self, x, skip):
        x = self.up(x)
        if self.gate is not None:
            skip, self.last_alpha = self.gate(x, skip)
        return self.conv(torch.cat([skip, x], dim=1))