# models/unet.py
"""U-Net with a classification head on the encoder (multi-task: segmentation + classification)."""
import torch.nn as nn

from models.blocks import DoubleConv, Down, Up
from models.heads import ClassifierHead


class UNet(nn.Module):
    def __init__(self, in_ch=3, num_classes=200, base=64, attention=False):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]       # 64,128,256,512,1024

        # Encoder (shared by both tasks)
        self.inc   = DoubleConv(in_ch, c[0])   # 256x256
        self.down1 = Down(c[0], c[1])          # 128
        self.down2 = Down(c[1], c[2])          # 64
        self.down3 = Down(c[2], c[3])          # 32
        self.down4 = Down(c[3], c[4])          # 16  <- bottleneck

        # Decoder (segmentation branch)
        self.up1 = Up(c[4], c[3], attention)
        self.up2 = Up(c[3], c[2], attention)
        self.up3 = Up(c[2], c[1], attention)
        self.up4 = Up(c[1], c[0], attention)
        self.seg_out = nn.Conv2d(c[0], 1, kernel_size=1)          # 1 channel: bird vs background

        # Classification branch
        self.cls_head = ClassifierHead(c[4], num_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        cls_logits = self.cls_head(x5)

        d = self.up1(x5, x4)
        d = self.up2(d, x3)
        d = self.up3(d, x2)
        d = self.up4(d, x1)
        seg_logits = self.seg_out(d)

        return {"seg": seg_logits, "cls": cls_logits}

    def attention_maps(self):
        """Attention maps from the last forward pass (empty list for the plain U-Net)."""
        return [u.last_alpha for u in (self.up1, self.up2, self.up3, self.up4) if u.last_alpha is not None]


if __name__ == "__main__":                       # quick shape test: python -m models.unet
    import torch
    m = UNet()
    out = m(torch.randn(2, 3, 256, 256))
    print(out["seg"].shape, out["cls"].shape)    # [2,1,256,256] [2,200]
    print(f"Params: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M")