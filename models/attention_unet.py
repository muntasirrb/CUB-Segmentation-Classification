# models/attention_unet.py
"""Attention U-Net: identical to UNet, but each skip connection passes through an AttentionGate."""
from models.unet import UNet


class AttentionUNet(UNet):
    def __init__(self, in_ch=3, num_classes=200, base=64):
        super().__init__(in_ch, num_classes, base, attention=True)


def build_model(name, num_classes=200):
    """Factory used by train.py --model {unet, attention_unet}."""
    models = {"unet": UNet, "attention_unet": AttentionUNet}
    if name not in models:
        raise ValueError(f"Unknown model '{name}', choose from {list(models)}")
    return models[name](num_classes=num_classes)


if __name__ == "__main__":
    import torch
    m = AttentionUNet()
    out = m(torch.randn(2, 3, 256, 256))
    print(out["seg"].shape, out["cls"].shape)
    print([a.shape for a in m.attention_maps()])   # 4 maps: 32,64,128,256 px
    print(f"Params: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M")