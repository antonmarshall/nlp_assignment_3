import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import DATA_DIR, DEV_FRACTION, LABEL_NAMES, RANDOM_SEED
from src.data_loading import get_splits


def main():
    print("Refreshing train/dev/test CSVs (same as A1)...")
    splits = get_splits(seed=RANDOM_SEED, dev_fraction=DEV_FRACTION, save_csv=True)
    train_texts, train_labels = splits["train"]
    dev_texts, dev_labels = splits["dev"]
    test_texts, test_labels = splits["test"]

    def counts(labels):
        c = {n: 0 for n in LABEL_NAMES}
        for y in labels:
            c[LABEL_NAMES[y]] += 1
        return c

    meta = {
        "seed": RANDOM_SEED,
        "dev_fraction": DEV_FRACTION,
        "train_size": len(train_texts),
        "dev_size": len(dev_texts),
        "test_size": len(test_texts),
        "label_names": LABEL_NAMES,
        "train_label_counts": counts(train_labels),
        "dev_label_counts": counts(dev_labels),
        "test_label_counts": counts(test_labels),
    }
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "split_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"  train={meta['train_size']} dev={meta['dev_size']} test={meta['test_size']} seed={RANDOM_SEED}")
    print("  train label counts:", meta["train_label_counts"])


if __name__ == "__main__":
    main()
