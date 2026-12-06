# utils/metrics.py
"""Segmentation (IoU / mIoU) and classification (top-k, macro P/R/F1, confusion matrix, per-class) metrics."""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix


# ---------- Segmentation ----------
@torch.no_grad()
def iou_per_image(seg_logits, mask, threshold=0.5, eps=1e-7):
    """Foreground and background IoU for each image in the batch. Returns two tensors of shape [B]."""
    pred = (torch.sigmoid(seg_logits) > threshold).flatten(1).float()
    gt = mask.flatten(1).float()
    fg = ((pred * gt).sum(1) + eps) / (((pred + gt) > 0).float().sum(1) + eps)
    p0, g0 = 1 - pred, 1 - gt
    bg = ((p0 * g0).sum(1) + eps) / (((p0 + g0) > 0).float().sum(1) + eps)
    return fg, bg


# ---------- Classification ----------
@torch.no_grad()
def topk_correct(cls_logits, labels, ks=(1, 5)):
    """Number of samples whose true label is in the top-k predictions, for each k."""
    topk = cls_logits.topk(max(ks), dim=1).indices          # [B, 5]
    hits = topk.eq(labels.unsqueeze(1))                      # [B, 5] bool
    return {k: hits[:, :k].any(1).sum().item() for k in ks}


class MetricTracker:
    """Accumulate everything across batches, then call compute() once per epoch."""
    def __init__(self):
        self.fg, self.bg, self.y_true, self.y_pred = [], [], [], []
        self.top1 = self.top5 = self.n = 0
        self.losses = {}

    def update(self, out, mask, label, loss_parts=None):
        fg, bg = iou_per_image(out["seg"], mask)
        self.fg.append(fg.cpu()); self.bg.append(bg.cpu())
        tk = topk_correct(out["cls"], label)
        self.top1 += tk[1]; self.top5 += tk[5]; self.n += label.size(0)
        self.y_true.append(label.cpu()); self.y_pred.append(out["cls"].argmax(1).cpu())
        for k, v in (loss_parts or {}).items():
            self.losses.setdefault(k, []).append(v)

    def compute(self, full=False):
        fg, bg = torch.cat(self.fg), torch.cat(self.bg)
        y_true, y_pred = torch.cat(self.y_true).numpy(), torch.cat(self.y_pred).numpy()
        res = {k: float(np.mean(v)) for k, v in self.losses.items()}
        res.update({
            "iou_fg": fg.mean().item(),                           # bird IoU
            "miou": ((fg + bg) / 2).mean().item(),               # mean over the 2 classes
            "acc": self.top1 / self.n,                            # top-1
            "top5": self.top5 / self.n,
        })
        if full:                                                  # the expensive parts, used only by evaluate.py
            p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
            res.update({"precision": p, "recall": r, "f1": f1})
            res["y_true"], res["y_pred"] = y_true, y_pred
            res["iou_per_image"] = fg.numpy()
        return res


def get_confusion_matrix(y_true, y_pred, num_classes):
    return confusion_matrix(y_true, y_pred, labels=range(num_classes))


def per_class_metrics(y_true, y_pred, class_names, csv_path=None):
    """One row per class: accuracy, precision, recall, F1, support."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0)
    acc = [(y_pred[y_true == c] == c).mean() if (y_true == c).any() else 0.0
           for c in range(len(class_names))]
    df = pd.DataFrame({"class": class_names, "accuracy": acc, "precision": p,
                       "recall": r, "f1": f1, "support": support})
    if csv_path:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
    return df