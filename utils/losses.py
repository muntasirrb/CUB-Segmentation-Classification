# utils/losses.py
"""Multi-task loss: (BCE + Dice) for the mask + Cross-Entropy for the class."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """1 - Dice, where Dice = 2|P∩G| / (|P| + |G|), computed per image on sigmoid probabilities."""
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        probs = torch.sigmoid(logits).flatten(1)          # [B, H*W]
        target = target.flatten(1)
        inter = (probs * target).sum(1)
        dice = (2 * inter + self.smooth) / (probs.sum(1) + target.sum(1) + self.smooth)
        return 1 - dice.mean()


class MultiTaskLoss(nn.Module):
    def __init__(self, seg_weight=1.0, cls_weight=1.0, label_smoothing=0.1):
        super().__init__()
        self.seg_weight, self.cls_weight = seg_weight, cls_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, out, mask, label):
        seg_logits = out["seg"].float()                   # compute the loss in fp32 even under AMP
        seg_loss = self.bce(seg_logits, mask) + self.dice(seg_logits, mask)
        cls_loss = self.ce(out["cls"].float(), label)
        total = self.seg_weight * seg_loss + self.cls_weight * cls_loss
        return total, {"seg_loss": seg_loss.item(), "cls_loss": cls_loss.item(), "loss": total.item()}