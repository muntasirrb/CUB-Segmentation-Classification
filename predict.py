# predict.py
"""Demo: run a trained model on one image.
  python predict.py --model attention_unet --index 120          # test image, with ground truth
  python predict.py --model unet --index random                 # random test image
  python predict.py --model attention_unet --image bird.jpg     # any photo, no ground truth
  add --attention to also show the attention map (attention_unet only)"""
import argparse, random
from pathlib import Path

import torch
from PIL import Image
import matplotlib.pyplot as plt

import config
from data.dataset import CUBDataset, load_metadata, get_class_names
from data.splits import make_splits
from data.transforms import get_eval_transform
from evaluate import load_checkpoint
from utils import viz


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="attention_unet", choices=["unet", "attention_unet"])
    p.add_argument("--tag", default="")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--index", help="test-set index, or 'random'")
    g.add_argument("--image", help="path to any image file")
    p.add_argument("--attention", action="store_true", help="also plot the attention map")
    return p.parse_args()


@torch.no_grad()
def predict(model, img_tensor):
    """[3,H,W] normalized image -> (binary mask [1,H,W], top-5 (class_idx, prob) list)."""
    out = model(img_tensor.unsqueeze(0).to(config.DEVICE))
    mask = (torch.sigmoid(out["seg"].float()) > 0.5).float().cpu()[0]
    probs = torch.softmax(out["cls"].float(), dim=1)[0]
    p, idx = probs.topk(5)
    return mask, list(zip(idx.tolist(), p.tolist()))


def demo_test_image(model, class_names, index, out_dir):
    """Mode 1: the guideline's 3-panel figure, with ground truth."""
    _, _, test_df = make_splits()
    ds = CUBDataset(test_df, get_eval_transform(), config.DATA_DIR, config.SEG_DIR)
    i = random.randrange(len(ds)) if index == "random" else int(index)
    s = ds[i]
    mask, top5 = predict(model, s["image"])
    inter = (mask * s["mask"]).sum()
    union = ((mask + s["mask"]) > 0).float().sum().clamp(min=1)
    iou = (inter / union).item()

    true_name, pred_name = class_names[s["label"]], class_names[top5[0][0]]
    path = out_dir / f"test_{i:04d}.png"
    viz.show_prediction(s["image"], s["mask"], mask, true_name, pred_name, iou, path)

    print(f"Test index {i}")
    print(f"  True : {true_name}")
    print(f"  Pred : {pred_name}  ({'correct' if true_name == pred_name else 'WRONG'})")
    print(f"  IoU  : {iou:.3f}")
    print_top5(top5, class_names)
    return s["image"], path


def demo_any_image(model, class_names, image_path, out_dir):
    """Mode 2: a new photo. No true mask or label, so show image | predicted overlay + top-5."""
    pil = Image.open(image_path).convert("RGB")
    dummy = Image.new("L", pil.size)                      # the transform is joint, so it needs a mask
    img, _ = get_eval_transform()(pil, dummy)
    mask, top5 = predict(model, img)

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(viz.to_numpy_img(img)); ax[0].set_title("Input")
    ax[1].imshow(viz.overlay_mask(img, mask)); ax[1].set_title("Predicted mask")
    for a in ax: a.axis("off")
    lines = [f"{class_names[c]}: {p:.1%}" for c, p in top5]
    fig.suptitle("Top-5: " + " | ".join(lines[:3]) + "\n" + " | ".join(lines[3:]), fontsize=10)
    path = out_dir / f"{Path(image_path).stem}_pred.png"
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

    print(f"Image: {image_path}")
    print_top5(top5, class_names)
    return img, path


def print_top5(top5, class_names):
    print("  Top-5:")
    for rank, (c, p) in enumerate(top5, 1):
        print(f"    {rank}. {class_names[c]:<35} {p:.1%}")


@torch.no_grad()
def save_attention(model, img, path):
    """Finest attention map (256x256): bright = the skip features the gate let through."""
    model(img.unsqueeze(0).to(config.DEVICE))
    alpha = model.attention_maps()[-1][0, 0].float().cpu().numpy()
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(viz.to_numpy_img(img)); ax[0].set_title("Input")
    ax[1].imshow(viz.to_numpy_img(img)); ax[1].imshow(alpha, cmap="jet", alpha=0.5)
    ax[1].set_title("Attention gate (finest level)")
    for a in ax: a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    args = get_args()
    run = args.model + (f"_{args.tag}" if args.tag else "")
    out_dir = Path(config.OUTPUT_DIR) / run / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_checkpoint(run, args.model)
    class_names = get_class_names(load_metadata())

    if args.index is not None:
        img, path = demo_test_image(model, class_names, args.index, out_dir)
    else:
        img, path = demo_any_image(model, class_names, args.image, out_dir)
    print(f"Saved {path}")

    if args.attention:
        if args.model != "attention_unet":
            print("--attention only works with attention_unet")
        else:
            ap = path.with_name(path.stem + "_attention.png")
            save_attention(model, img, ap)
            print(f"Saved {ap}")


if __name__ == "__main__":
    main()
