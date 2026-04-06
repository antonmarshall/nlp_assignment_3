"""
Read test confusion matrix from outputs/roberta_ag_news/metrics.json and save a PNG
like Assignment 2 (heatmap). Output: report/figures/confusion_matrix_test.png
(pdflatex includes it from report/).
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import FIGURES_DIR, LABEL_NAMES, OUTPUTS_DIR
from src.plotting import plot_confusion_matrix


def main():
    metrics_path = os.path.join(OUTPUTS_DIR, "roberta_ag_news", "metrics.json")
    if not os.path.isfile(metrics_path):
        raise SystemExit(f"Missing {metrics_path} — run scripts/train_roberta.py first.")

    with open(metrics_path, encoding="utf-8") as f:
        data = json.load(f)
    cm = data.get("confusion_matrix_test")
    if not cm:
        raise SystemExit("metrics.json has no confusion_matrix_test")

    model = data.get("model", "Transformer")
    title = f"{model} — test confusion matrix"

    os.makedirs(FIGURES_DIR, exist_ok=True)
    out = os.path.join(FIGURES_DIR, "confusion_matrix_test.png")
    plot_confusion_matrix(cm, LABEL_NAMES, title, save_path=out)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
