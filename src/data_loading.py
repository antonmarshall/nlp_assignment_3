from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import RANDOM_SEED, DEV_FRACTION, LABEL_NAMES, DATA_DIR


def load_ag_news():
    train_ds = load_dataset("sh0416/ag_news", split="train")
    test_ds = load_dataset("sh0416/ag_news", split="test")
    return train_ds, test_ds


def _get_text_and_label(ex):
    if "text" in ex:
        text = ex["text"]
    else:
        title = ex.get("title", "")
        desc = ex.get("description", "")
        text = f"{title} {desc}".strip()
    label = int(ex["label"])
    if label > 0:
        label = label - 1
    return text, label


def split_train_dev(train_ds, seed=RANDOM_SEED, dev_fraction=DEV_FRACTION):
    texts = []
    labels = []
    for ex in train_ds:
        t, l = _get_text_and_label(ex)
        texts.append(t)
        labels.append(l)
    train_texts, dev_texts, train_labels, dev_labels = train_test_split(
        texts, labels, test_size=dev_fraction, random_state=seed, stratify=labels
    )
    return train_texts, dev_texts, train_labels, dev_labels


def get_splits(seed=RANDOM_SEED, dev_fraction=DEV_FRACTION, save_csv=True):
    train_ds, test_ds = load_ag_news()
    train_texts, dev_texts, train_labels, dev_labels = split_train_dev(
        train_ds, seed=seed, dev_fraction=dev_fraction
    )

    test_texts = []
    test_labels = []
    for ex in test_ds:
        t, l = _get_text_and_label(ex)
        test_texts.append(t)
        test_labels.append(l)

    if save_csv:
        import os

        os.makedirs(DATA_DIR, exist_ok=True)
        for name, texts, labels in [
            ("train", train_texts, train_labels),
            ("dev", dev_texts, dev_labels),
            ("test", test_texts, test_labels),
        ]:
            df = pd.DataFrame({"text": texts, "label": labels})
            df["label_name"] = [LABEL_NAMES[i] for i in labels]
            df.to_csv(os.path.join(DATA_DIR, f"{name}.csv"), index=False)

    return {
        "train": (train_texts, train_labels),
        "dev": (dev_texts, dev_labels),
        "test": (test_texts, test_labels),
        "label_names": LABEL_NAMES,
        "seed": seed,
        "dev_fraction": dev_fraction,
    }
