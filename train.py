# train.py
"""Train UNet or AttentionUNet jointly for segmentation and classification.
Usage: python train.py --model unet   |   python train.py --model attention_unet"""
import argparse, json, time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import config
from data.dataset import CUBDataset
from data.splits import make_splits, expand_train
from data.transforms import get_train_transform, get_eval_transform
from models.attention_unet import build_model
from utils.losses import MultiTaskLoss
from utils.metrics import MetricTracker
from utils.viz import plot_history


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unet", choices=["unet", "attention_unet"])
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--lr", type=float, default=config.LR)
    p.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--seg_weight", type=float, default=config.SEG_WEIGHT)
    p.add_argument("--cls_weight", type=float, default=config.CLS_WEIGHT)
    p.add_argument("--tag", default="", help="suffix for run names, e.g. for the hyperparameter study")
    return p.parse_args()


def make_loaders(bs):
    train_df, val_df, _ = make_splits()
    train_df = expand_train(train_df, config.AUG_FACTOR)      # each image seen AUG_FACTOR times per epoch, augmented differently
    kw = dict(data_dir=config.DATA_DIR, seg_dir=config.SEG_DIR)
    train_ds = CUBDataset(train_df, get_train_transform(), **kw)
    val_ds = CUBDataset(val_df, get_eval_transform(), **kw)
    lk = dict(num_workers=config.NUM_WORKERS, pin_memory=True,
              persistent_workers=config.NUM_WORKERS > 0)
    return (DataLoader(train_ds, bs, shuffle=True, drop_last=True, **lk),
            DataLoader(val_ds, bs, shuffle=False, **lk))


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over the loader. Trains if an optimizer is given, otherwise evaluates."""
    train = optimizer is not None
    model.train(train)
    tracker = MetricTracker()
    with torch.set_grad_enabled(train):
        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.USE_AMP):
                out = model(img)
            loss, parts = criterion(out, mask, label)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            tracker.update(out, mask, label, parts)
    return tracker.compute()


def main():
    args = get_args()
    config.set_seed(config.SEED)
    device = torch.device(config.DEVICE)
    torch.backends.cudnn.benchmark = True                      # pick the fastest conv algorithms for fixed 256x256 input

    run = args.model + (f"_{args.tag}" if args.tag else "")
    ckpt_dir, out_dir = Path(config.CHECKPOINT_DIR), Path(config.OUTPUT_DIR) / run
    ckpt_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = make_loaders(args.batch_size)
    model = build_model(args.model, config.NUM_CLASSES).to(device)
    criterion = MultiTaskLoss(args.seg_weight, args.cls_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=1, pct_start=0.1)

    history, best = {}, -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        for k in ("loss", "seg_loss", "cls_loss", "miou", "acc"):
            history.setdefault(f"train_{k}", []).append(tr[k])
            history.setdefault(f"val_{k}", []).append(va[k])

        score = (va["miou"] + va["acc"]) / 2                   # one number that balances both tasks
        flag = ""
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args), "val": va},
                       ckpt_dir / f"{run}_best.pt")
            flag = "  * saved"
        print(f"[{epoch:03d}/{args.epochs}] {time.time()-t0:5.1f}s | "
              f"train loss {tr['loss']:.3f} acc {tr['acc']:.3f} mIoU {tr['miou']:.3f} | "
              f"val loss {va['loss']:.3f} acc {va['acc']:.3f} top5 {va['top5']:.3f} "
              f"mIoU {va['miou']:.3f} IoU {va['iou_fg']:.3f}{flag}")

        json.dump(history, open(out_dir / "history.json", "w"), indent=1)
        plot_history(history, out_dir / "curves.png")           # refreshed every epoch, so you can watch it live

    print(f"Best val score {best:.4f}. Checkpoint: {ckpt_dir / f'{run}_best.pt'}")


if __name__ == "__main__":                                     # required on Windows when num_workers > 0
    main()