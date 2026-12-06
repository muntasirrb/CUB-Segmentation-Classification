# evaluate.py
"""Test-set evaluation: all metrics, per-class table, confusion matrix, example panels.
Usage: python evaluate.py --model unet   |   python evaluate.py --model attention_unet"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

import config
from data.dataset import CUBDataset, load_metadata, get_class_names
from data.splits import make_splits
from data.transforms import get_eval_transform
from models.attention_unet import build_model
from utils.losses import MultiTaskLoss
from utils.metrics import MetricTracker, per_class_metrics
from utils import viz


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unet", choices=["unet", "attention_unet"])
    p.add_argument("--tag", default="")
    p.add_argument("--n_examples", type=int, default=8, help="prediction panels to save")
    return p.parse_args()


def load_checkpoint(run, model_name):
    """Rebuild the architecture, then load the best weights saved by train.py."""
    ckpt = torch.load(Path(config.CHECKPOINT_DIR) / f"{run}_best.pt", map_location=config.DEVICE)
    model = build_model(model_name, config.NUM_CLASSES).to(config.DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()                                   # BatchNorm uses running stats, dropout off
    print(f"Loaded {run} from epoch {ckpt['epoch']}")
    return model


@torch.no_grad()
def run_test(model, loader, criterion):
    """One pass over the test set, feeding every batch to the MetricTracker."""
    tracker = MetricTracker()
    for batch in tqdm(loader, desc="Testing"):
        img = batch["image"].to(config.DEVICE, non_blocking=True)
        mask = batch["mask"].to(config.DEVICE, non_blocking=True)
        label = batch["label"].to(config.DEVICE, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.USE_AMP):
            out = model(img)
        _, parts = criterion(out, mask, label)
        tracker.update(out, mask, label, parts)
    return tracker.compute(full=True)


@torch.no_grad()
def save_examples(model, ds, class_names, out_dir, n):
    """Required panel: true/pred class + IoU above image | true overlay | pred overlay."""
    out_dir.mkdir(parents=True, exist_ok=True)
    idxs = np.random.default_rng(config.SEED).choice(len(ds), n, replace=False)
    for i in idxs:
        s = ds[int(i)]
        out = model(s["image"].unsqueeze(0).to(config.DEVICE))
        pred_mask = (torch.sigmoid(out["seg"].float()) > 0.5).float().cpu()[0]
        pred_cls = out["cls"].argmax(1).item()
        inter = (pred_mask * s["mask"]).sum()
        union = ((pred_mask + s["mask"]) > 0).float().sum()
        iou = (inter / union.clamp(min=1)).item()
        viz.show_prediction(s["image"], s["mask"], pred_mask,
                            class_names[s["label"]], class_names[pred_cls], iou,
                            out_dir / f"test_{int(i):04d}.png")


def main():
    args = get_args()
    config.set_seed(config.SEED)
    run = args.model + (f"_{args.tag}" if args.tag else "")
    out_dir = Path(config.OUTPUT_DIR) / run
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data: the test split only, with eval transforms (resize + normalize, no augmentation)
    _, _, test_df = make_splits()
    class_names = get_class_names(load_metadata())
    test_ds = CUBDataset(test_df, get_eval_transform(), config.DATA_DIR, config.SEG_DIR)
    loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                        num_workers=config.NUM_WORKERS, pin_memory=True)

    # 2. Model + metrics
    model = load_checkpoint(run, args.model)
    res = run_test(model, loader, MultiTaskLoss(config.SEG_WEIGHT, config.CLS_WEIGHT))

    # 3. Headline numbers -> console + JSON (for the slides' comparison table)
    keys = ["miou", "iou_fg", "acc", "top5", "precision", "recall", "f1"]
    summary = {k: float(res[k]) for k in keys}
    print("\n".join(f"{k:>10}: {v:.4f}" for k, v in summary.items()))
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    # 4. Per-class table + plot, and the 200x200 confusion matrix heatmap
    y_true, y_pred = np.asarray(res["y_true"]), np.asarray(res["y_pred"])
    pc = per_class_metrics(y_true, y_pred, class_names, out_dir / "per_class.csv")
    viz.plot_per_class_metrics(pc, out_dir / "per_class.png", k=15)
    cm = confusion_matrix(y_true, y_pred, labels=range(config.NUM_CLASSES))
    viz.plot_confusion_matrix(cm, out_dir / "confusion_matrix.png")

    # 5. Example panels for the report / demo
    save_examples(model, test_ds, class_names, out_dir / "examples", args.n_examples)
    print(f"Saved everything to {out_dir}")


if __name__ == "__main__":
    main()