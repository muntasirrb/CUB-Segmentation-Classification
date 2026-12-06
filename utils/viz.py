# utils/viz.py
"""All plotting helpers: EDA figures, mask overlays, prediction panels, training curves."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # render to files; works without a display
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from data.transforms import denormalize

# ---------- 1. Converting tensors and masks ----------
def to_numpy_img(img):
    """Turn a PIL image or a normalized [3,H,W] tensor into an HxWx3 float array in the range 0 to 1."""
    if isinstance(img, torch.Tensor):
        img = denormalize(img.cpu()).clamp(0, 1).permute(1, 2, 0).numpy()
    else:
        img = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return img

def to_numpy_mask(mask):
    """Turn a PIL image, a [1,H,W] or [H,W] tensor, or an array into a binary HxW array."""
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().squeeze().numpy()
    return (np.asarray(mask) > 0.5).astype(np.uint8) if np.asarray(mask).max() <= 1 \
        else (np.asarray(mask) > 127).astype(np.uint8)

def overlay_mask(img, mask, color=(1.0, 0.0, 0.0), alpha=0.45):
    """Blend a colored mask over the image: out = (1 - a) * img + a * color, but only where mask == 1."""
    img, mask = to_numpy_img(img), to_numpy_mask(mask)
    out = img.copy()
    m = mask.astype(bool)
    out[m] = (1 - alpha) * img[m] + alpha * np.array(color)
    return out

def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

# ---------- 2. EDA figures ----------
def plot_class_distribution(df, path=None, title="Images per class"):
    counts = df["label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(counts.index, counts.values, width=1.0)
    ax.axhline(counts.mean(), ls="--", c="k", lw=1, label=f"mean = {counts.mean():.1f}")
    ax.set(xlabel="Class id", ylabel="Images", title=title)
    ax.legend()
    _save(fig, path)

def plot_split_sizes(splits: dict, path=None):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(list(splits), [len(d) for d in splits.values()])
    for i, d in enumerate(splits.values()):
        ax.text(i, len(d), str(len(d)), ha="center", va="bottom")
    ax.set(ylabel="Images", title="Train / val / test split")
    _save(fig, path)

def plot_hist(values, path=None, title="", xlabel="", bins=50):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(values, bins=bins)
    ax.set(title=title, xlabel=xlabel, ylabel="Count")
    _save(fig, path)

def plot_size_scatter(widths, heights, path=None):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(widths, heights, s=3, alpha=0.3)
    ax.set(xlabel="Width (px)", ylabel="Height (px)", title="Original image sizes")
    _save(fig, path)

def show_threshold_demo(img, raw_mask, threshold, path=None):
    """Image | raw grayscale mask | mask after thresholding at `threshold`."""
    raw = np.asarray(raw_mask)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(to_numpy_img(img)); axes[0].set_title("Image")
    axes[1].imshow(raw, cmap="gray"); axes[1].set_title("Raw mask (0-255)")
    axes[2].imshow(raw >= threshold, cmap="gray"); axes[2].set_title(f"Binary (>= {threshold})")
    for a in axes: a.axis("off")
    _save(fig, path)

def show_overlay_grid(samples, path=None, nrows=3, ncols=3):
    """samples: a list of (img, mask, title). Draws the 3x3 overlay grid the guideline asks for."""
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    for ax, (img, mask, title) in zip(axes.flat, samples):
        ax.imshow(overlay_mask(img, mask))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    _save(fig, path)

# ---------- 3. Prediction panel (stages 3 and 4) ----------
def show_prediction(img, true_mask, pred_mask, true_name, pred_name, iou, path=None):
    """True and predicted class plus IoU on top, then three panels: image | true overlay | predicted overlay."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    ok = "correct" if true_name == pred_name else "wrong"
    fig.suptitle(f"True: {true_name}   |   Pred: {pred_name} ({ok})   |   IoU = {iou:.3f}", fontsize=12)
    axes[0].imshow(to_numpy_img(img)); axes[0].set_title("Original")
    axes[1].imshow(overlay_mask(img, true_mask, (0, 1, 0))); axes[1].set_title("True mask")
    axes[2].imshow(overlay_mask(img, pred_mask, (1, 0, 0))); axes[2].set_title("Predicted mask")
    for a in axes: a.axis("off")
    _save(fig, path)


# ---------- 4. Training and evaluation plots ----------
def plot_history(history: dict, path=None):
    """history: {'train_loss': [...], 'val_loss': [...], 'val_miou': [...], 'val_acc': [...]}."""
    keys = [k for k in ("loss", "miou", "acc") if any(k in h for h in history)]
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4))
    for ax, k in zip(np.atleast_1d(axes), keys):
        for name, vals in history.items():
            if name.endswith(k):
                ax.plot(range(1, len(vals) + 1), vals, label=name)
        ax.set(xlabel="Epoch", title=k); ax.legend()
    _save(fig, path)


def plot_confusion_matrix(cm, path=None, normalize=True):
    """cm: a 200x200 array. Row-normalized so each row shows per-class recall; labels hidden because 200 won't fit."""
    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(10, 9))
    sns.heatmap(cm, cmap="viridis", ax=ax, xticklabels=False, yticklabels=False, cbar=True)
    ax.set(xlabel="Predicted class", ylabel="True class", title="Confusion matrix (row-normalized)")
    _save(fig, path)

def plot_train_vs_val(history, metric, title, path):
    """One figure: train_<metric> and val_<metric> per epoch."""
    tr, va = history.get(f"train_{metric}"), history.get(f"val_{metric}")
    if tr is None or va is None:
        print(f"[skip] history has no train_/val_{metric}")
        return
    ep = range(1, len(tr) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ep, tr, label="train", lw=2)
    ax.plot(ep, va, label="validation", lw=2)
    best = int(np.argmax(va)) if metric != "loss" else int(np.argmin(va))
    ax.axvline(best + 1, ls="--", c="gray", lw=1, label=f"best val (ep {best + 1})")
    ax.set(xlabel="epoch", ylabel=metric, title=title)
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_model_comparison(results, path, metrics=("acc", "precision", "recall", "f1")):
    """Grouped bars: one group per metric, one bar per model, value printed on top."""
    names = list(results)
    x = np.arange(len(metrics))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, n in enumerate(names):
        vals = [results[n][m] for m in metrics]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w, label=n)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, ["accuracy" if m == "acc" else m for m in metrics])
    ax.set(ylim=(0, 1), ylabel="score (test set, macro)", title="U-Net vs Attention U-Net")
    ax.grid(axis="y", alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def plot_per_class_metrics(df, path, k=15):
    """Top: accuracy/precision/recall/F1 for all 200 classes, sorted by F1.
    Bottom: the k worst and k best classes by F1, with their names."""
    d = df.sort_values("f1").reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(16, 11), gridspec_kw={"height_ratios": [1, 1.4]})

    # (a) Overview: one line per metric across all classes
    for m in ("accuracy", "precision", "recall", "f1"):
        axes[0].plot(d.index, d[m], label=m, lw=1.2)
    axes[0].set(xlabel="classes (sorted by F1)", ylabel="score", ylim=(0, 1.02),
                title="Per-class metrics, all classes")
    axes[0].grid(alpha=0.3); axes[0].legend(ncol=4)

    # (b) Detail: the k worst and k best classes, grouped bars
    sub = pd.concat([d.head(k), d.tail(k)]).reset_index(drop=True)
    x, w = np.arange(len(sub)), 0.2
    for i, m in enumerate(("accuracy", "precision", "recall", "f1")):
        axes[1].bar(x + (i - 1.5) * w, sub[m], w, label=m)
    axes[1].axvline(k - 0.5, c="k", ls="--", lw=1)          # separates worst | best
    axes[1].set_xticks(x, sub["class"], rotation=75, ha="right", fontsize=8)
    axes[1].set(ylabel="score", ylim=(0, 1.02), title=f"{k} worst (left) and {k} best (right) classes by F1")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(ncol=4)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)
