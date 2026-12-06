# CUB-200 Multi-Task U-Net

Joint **bird segmentation** and **200-species classification** on CUB-200-2011, comparing a
**U-Net** and an **Attention U-Net** that share one encoder between a mask decoder and a classifier head.

## Results (test set, 5,794 images)

| Model | mIoU | Bird IoU | Top-1 | Top-5 | Macro F1 | Params |
|---|---|---|---|---|---|---|
| U-Net | 0.927 | 0.874 | 64.0% | 86.6% | 0.639 | 31.7M |
| Attention U-Net | 0.927 | 0.874 | **65.0%** | **86.9%** | **0.648** | 32.0M |

The two models segment equally well. Attention gates add a small gain on every classification metric at +1% parameters.

## Method

- **Masks:** CUB masks merge 5 annotators (values 0, 51, ..., 255). Thresholding at 128 is a 3-of-5 majority vote.
- **Model:** U-Net encoder (64 to 1024 channels). The decoder predicts a 1-channel mask, and a classifier head
  (global average pool, MLP) on the bottleneck predicts the species. The Attention U-Net adds additive attention gates
  (Oktay et al., 2018) on every skip connection.
- **Loss:** `SEG_WEIGHT * (BCE + Dice) + CLS_WEIGHT * CrossEntropy(label_smoothing=0.1)`. Dice handles the
  foreground imbalance (the bird covers about 13% of each image on average).
- **Training:** joint (one optimizer, one backward pass), AdamW, OneCycleLR, bf16 AMP, 256x256 inputs, 50 epochs.
  Online augmentation on the train set only. Val is 10% of the official train split, stratified per class.
  Checkpoint chosen by best `(val mIoU + val acc) / 2`.

## Project structure

```
config.py              paths and hyperparameters
data/                  dataset.py, splits.py, transforms.py
models/                blocks.py, heads.py, unet.py, attention_unet.py
utils/                 losses.py, metrics.py, viz.py
explore.py             EDA figures      -> outputs/eda/
train.py               training         -> checkpoints/, outputs/<run>/history.json
evaluate.py            test metrics     -> outputs/<run>/
compare.py             curves + model comparison bar chart
predict.py             single-image demo
find_worst.py          rank test images by IoU
```

## Setup

1. Install PyTorch for your CUDA version from pytorch.org (RTX 50-series needs CUDA 12.8 builds), then:
   `pip install -r requirements.txt`
2. Download [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) and its segmentation masks,
   and set `DATA_DIR` and `SEG_DIR` in `config.py` to point at them.

## Usage

```bash
python explore.py                                   # EDA
python train.py --model unet                        # train
python train.py --model attention_unet
python evaluate.py --model unet                     # test metrics + plots
python evaluate.py --model attention_unet
python compare.py                                   # curves + comparison chart
python predict.py --model attention_unet --index random --attention   # demo on a test image
python predict.py --model attention_unet --image path/to/bird.jpg      # demo on any photo
```

Trained weights are not in the repo (too large). Download them from the Releases page into `checkpoints/`.

## Outputs

- `outputs/eda/`: class distribution, image sizes, mask coverage, threshold demo, 3x3 overlay grid
- `outputs/<run>/`: loss / mIoU / top-5 curves, per-class metrics, 200x200 confusion matrix, test_metrics.json
- `outputs/comparison_test.png`: accuracy, precision, recall and F1 for both models

## Acknowledgements

Wah et al., *The Caltech-UCSD Birds-200-2011 Dataset*, 2011.
Ronneberger et al., *U-Net*, 2015. Oktay et al., *Attention U-Net*, 2018.
Developed for CSE428 (Fall 2026).