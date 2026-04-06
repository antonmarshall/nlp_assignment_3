import os

import pandas as pd
from datasets import Dataset, DatasetDict

from .config import DATA_DIR


def csv_splits_to_hf() -> DatasetDict:
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8")
    dev_df = pd.read_csv(os.path.join(DATA_DIR, "dev.csv"), encoding="utf-8")
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8")
    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False)
    dev_ds = Dataset.from_pandas(dev_df[["text", "label"]], preserve_index=False)
    test_ds = Dataset.from_pandas(test_df[["text", "label"]], preserve_index=False)
    return DatasetDict(train=train_ds, dev=dev_ds, test=test_ds)


def csv_splits_exist() -> bool:
    return all(
        os.path.isfile(os.path.join(DATA_DIR, f"{n}.csv"))
        for n in ("train", "dev", "test")
    )
