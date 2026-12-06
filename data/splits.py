"""Train / validation / test splits."""
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from data.dataset import load_metadata

def make_splits(df: pd.DataFrame | None = None, val_fraction: float = config.VAL_FRACTION,
                seed: int = config.SEED, save: bool = True):
    """Return (train_df, val_df, test_df).

    - test  = the official test split, untouched until final evaluation
    - val   = a stratified slice of the official train split
    - train = everything else (the only part that gets augmented)
    """
    if df is None:
        df = load_metadata()

    official_train = df[df["is_train"] == 1]
    test_df = df[df["is_train"] == 0].reset_index(drop=True)

    # stratify=label -> every one of the 200 classes keeps ~10% of its images in val
    train_df, val_df = train_test_split(
        official_train, test_size=val_fraction,
        stratify=official_train["label"], random_state=seed,
    )
    train_df, val_df = train_df.reset_index(drop=True), val_df.reset_index(drop=True)

    if save:  # record the exact split so every run and every model uses the same images
        out = pd.concat([train_df.assign(split="train"), val_df.assign(split="val"),
                         test_df.assign(split="test")])
        out.to_csv(config.OUTPUT_DIR / "splits.csv", index=False)

    return train_df, val_df, test_df


def expand_train(train_df: pd.DataFrame, factor: int = config.AUG_FACTOR) -> pd.DataFrame:
    """Repeat each training image `factor` times. Because augmentation is random,
    each copy is seen differently -> factor x more (varied) samples per epoch."""
    return pd.concat([train_df] * factor, ignore_index=True)


if __name__ == "__main__":
    tr, va, te = make_splits()
    print(f"train {len(tr)} | val {len(va)} | test {len(te)}")
    print("val images per class (min/max):", va["label"].value_counts().agg(["min", "max"]).tolist())