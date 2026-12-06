# compare.py
"""Training curves for each run + test-set bar chart comparing the models.
Run after train.py and evaluate.py: python compare.py"""
import json
from pathlib import Path

import config
from utils import viz

RUNS = {"U-Net": "unet", "Attention U-Net": "attention_unet"}
OUT = Path(config.OUTPUT_DIR)


def main():
    # 1. Curves per run: loss, mIoU, top-5 (train vs val)
    for label, run in RUNS.items():
        hist = json.loads((OUT / run / "history.json").read_text())
        for metric, name in [("loss", "Loss"), ("miou", "mIoU"), ("top5", "Top-5 accuracy")]:
            viz.plot_train_vs_val(hist, metric, f"{label}: {name}", OUT / run / f"curves_{metric}.png")

    # 2. Test-set bar chart from evaluate.py's JSON files
    results = {label: json.loads((OUT / run / "test_metrics.json").read_text())
               for label, run in RUNS.items()}
    viz.plot_model_comparison(results, OUT / "comparison_test.png")
    for label, r in results.items():
        print(f"{label:>16}: " + " | ".join(f"{k} {r[k]:.3f}" for k in r))
    print(f"Saved curves to outputs/<run>/ and the bar chart to {OUT / 'comparison_test.png'}")


if __name__ == "__main__":
    main()