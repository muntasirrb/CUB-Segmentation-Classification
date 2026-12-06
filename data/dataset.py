"""CUB-200-2011 dataset: returns (image, binary mask, class label) for joint training."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

import config

def load_metadata(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Merge the dataset's text files into one table, one row per image.

    Columns: image_id, path, label (0-199), class_name, is_train (1/0)
    """
    images = pd.read_csv(data_dir / "images.txt", sep=" ", names=["image_id", "path"])
    labels = pd.read_csv(data_dir / "image_class_labels.txt", sep=" ", names=["image_id", "label"])
    split = pd.read_csv(data_dir / "train_test_split.txt", sep=" ", names=["image_id", "is_train"])
    classes = pd.read_csv(data_dir / "classes.txt", sep=" ", names=["label", "class_name"])

    df = images.merge(labels, on="image_id").merge(split, on="image_id")
    df = df.merge(classes, on="label")
    df["label"] -= 1  # files count classes 1-200; PyTorch expects 0-199
    # "001.Black_footed_Albatross" -> "black footed albatross" (format used in the plots)
    df["class_name"] = (df["class_name"].str.split(".", n=1).str[1]
                        .str.replace("_", " ").str.lower())
    return df.sort_values("image_id").reset_index(drop=True)

def get_class_names(df: pd.DataFrame) -> list[str]:
    """List where index i is the name of class i."""
    return df.drop_duplicates("label").sort_values("label")["class_name"].tolist()

class CUBDataset(Dataset):
    """Each item is a dict with image [3,H,W], mask [1,H,W] of 0/1, label, index.

    `transform` is a callable (image, mask) -> (image, mask) working on PIL images,
    defined in transforms.py. Image and mask must go through it *together*, so a
    random flip or crop hits both identically. If None, we only resize + normalize.
    """

    def __init__(self, df: pd.DataFrame, transform=None,
                 data_dir: Path = config.DATA_DIR, seg_dir: Path = config.SEG_DIR):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.img_dir = data_dir / "images"
        self.seg_dir = seg_dir

    def __len__(self) -> int:
        return len(self.df)

    def load_raw(self, idx: int):
        """Original-size PIL image and binary mask (used for plotting too)."""
        row = self.df.iloc[idx]
        image = Image.open(self.img_dir / row["path"]).convert("RGB")  # some are grayscale
        mask = Image.open((self.seg_dir / row["path"]).with_suffix(".png")).convert("L")
        # Guideline: masks hold annotator certainty 0-255; >= 128 counts as bird
        mask = Image.fromarray((np.array(mask) >= config.MASK_THRESHOLD).astype(np.uint8) * 255)
        return image, mask

    def __getitem__(self, idx: int) -> dict:
        image, mask = self.load_raw(idx)

        if self.transform is not None:
            image, mask = self.transform(image, mask)
        else:
            size = [config.IMG_SIZE, config.IMG_SIZE]
            image = TF.resize(image, size, interpolation=TF.InterpolationMode.BILINEAR)
            # NEAREST so the mask stays strictly 0/255, with no blurred in-between values
            mask = TF.resize(mask, size, interpolation=TF.InterpolationMode.NEAREST)

        if not torch.is_tensor(image):
            image = TF.normalize(TF.to_tensor(image), config.MEAN, config.STD)
        if not torch.is_tensor(mask):
            mask = (TF.to_tensor(mask) > 0.5).float()  # [1,H,W] with values 0.0 / 1.0

        return {
            "image": image,
            "mask": mask,
            "label": torch.tensor(self.df.iloc[idx]["label"], dtype=torch.long),
            "index": idx,
        }