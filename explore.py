# explore.py
"""Stage 1, EDA: class balance, image sizes, mask coverage, the threshold demo and the 3x3 overlay grid."""
import random
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import config
from data.dataset import load_metadata, CUBDataset
from data.splits import make_splits
from utils import viz

OUT = Path(config.OUTPUT_DIR) / "eda"

def main():
    config.set_seed(config.SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Metadata and splits
    df = load_metadata()
    train_df, val_df, test_df = make_splits()
    print(f"Total images: {len(df)} | classes: {df['label'].nunique()}")
    print(f"Train {len(train_df)} | Val {len(val_df)} | Test {len(test_df)}")

    viz.plot_split_sizes({"train": train_df, "val": val_df, "test": test_df}, OUT / "split_sizes.png")
    viz.plot_class_distribution(df, OUT / "class_distribution_all.png")
    viz.plot_class_distribution(train_df, OUT / "class_distribution_train.png", "Train images per class")

    counts = df["label"].value_counts()
    print(f"Images per class: min {counts.min()}, max {counts.max()}, mean {counts.mean():.1f}")

    # 2. Per-image statistics: size and how much of the image the bird covers
    ds = CUBDataset(df, transform=None, data_dir=config.DATA_DIR, seg_dir=config.SEG_DIR)
    widths, heights, coverage = [], [], []
    for i in tqdm(range(len(ds)), desc="Scanning images"):
        img, mask = ds.load_raw(i)
        w, h = img.size
        widths.append(w); heights.append(h)
        coverage.append(viz.to_numpy_mask(mask).mean())   # fraction of pixels that are bird
    coverage = np.array(coverage)

    viz.plot_size_scatter(widths, heights, OUT / "image_sizes.png")
    viz.plot_hist(coverage, OUT / "mask_coverage.png",
                  "Foreground (bird) fraction per image", "Fraction of pixels")
    print(f"Image size: width {np.mean(widths):.0f}±{np.std(widths):.0f}, "
          f"height {np.mean(heights):.0f}±{np.std(heights):.0f}")
    print(f"Mask coverage: mean {coverage.mean():.3f}, min {coverage.min():.3f}, max {coverage.max():.3f}")

    # 3. Why we threshold at 128: the raw masks are soft grayscale, not pure 0/255
    row = df.iloc[0]
    raw_path = Path(config.SEG_DIR) / Path(row["path"]).with_suffix(".png")
    raw_mask = Image.open(raw_path).convert("L")
    img, _ = ds.load_raw(0)
    print("Unique raw mask values:", np.unique(np.asarray(raw_mask))[:20])
    viz.show_threshold_demo(img, raw_mask, config.MASK_THRESHOLD, OUT / "threshold_demo.png")

    # 4. The 3x3 overlay grid: 9 random images from 9 different classes
    rng = random.Random(config.SEED)
    classes = rng.sample(sorted(df["label"].unique()), 9)
    samples = []
    for c in classes:
        idx = rng.choice(df.index[df["label"] == c].tolist())
        img, mask = ds.load_raw(df.index.get_loc(idx))
        samples.append((img, mask, df.loc[idx, "class_name"]))
    viz.show_overlay_grid(samples, OUT / "overlay_grid.png")

    print(f"Saved EDA figures to {OUT.resolve()}")


if __name__ == "__main__":
    main()