"""Confusion matrix figure (same idea as ag-news-baselines src/evaluation.py)."""

import os

import numpy as np


def plot_confusion_matrix(cm, label_names, title, save_path=None):
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        xticklabels=label_names,
        yticklabels=label_names,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        d = os.path.dirname(save_path) or "."
        os.makedirs(d, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
