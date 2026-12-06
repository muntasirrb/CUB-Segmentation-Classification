"""Central configuration for the CUB-200-2011 segmentation + classification project."""

from pathlib import Path
import random

import numpy as np
import torch

# ---------------------------------------------------------------- Paths
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path("D:\\FA001\\archive\\CUB_200_2011")   # <-- folder with images/, images.txt, ...
SEG_DIR = Path("D:\\FA001\\archive\\segmentations")    # <-- extracted segmentations.tar.gz
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"
for d in (CHECKPOINT_DIR, OUTPUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- Data
NUM_CLASSES = 200
IMG_SIZE = 256           # U-Net needs a size divisible by 16 (4 poolings)
MASK_THRESHOLD = 128     # guideline: mask >= 128 -> bird (1), else 0
VAL_FRACTION = 0.1       # taken from the official train split, stratified per class
AUG_FACTOR = 3 

# ImageNet stats: use these if you plug in a pretrained encoder
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------- Training
BATCH_SIZE = 64          
NUM_WORKERS = 12         # 9950X has 16 cores
EPOCHS = 50
LR = 3e-4
WEIGHT_DECAY = 1e-4
USE_AMP = True           # mixed precision: faster, less VRAM

# Joint loss = SEG_WEIGHT * (BCE + Dice) + CLS_WEIGHT * CrossEntropy
SEG_WEIGHT = 1.0
CLS_WEIGHT = 1.0

# ---------------------------------------------------------------- Misc
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int = SEED) -> None:
    """Make runs reproducible, so results in the slides can be regenerated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)