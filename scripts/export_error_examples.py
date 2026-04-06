from __future__ import annotations

import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from pathlib import Path
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from src.config import (
    EVAL_BATCH,
    LABEL_NAMES,
    MAX_LENGTH,
    OUTPUTS_DIR,
    OUTPUTS_TMP_DIR,
    RANDOM_SEED,
)
from src.hf_splits import csv_splits_exist, csv_splits_to_hf
from src.seed_utils import set_seed


def main() -> None:
    set_seed(RANDOM_SEED)
    print("Exporting misclassified test examples...")
    ckpt = Path(OUTPUTS_DIR) / "roberta_ag_news" / "checkpoint-best"
    if not ckpt.exists():
        raise SystemExit("Train RoBERTa first.")
    if not csv_splits_exist():
        raise SystemExit("Run: python scripts/prepare_data.py")

    test = csv_splits_to_hf()["test"]
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))

    def tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )

    ds = test.map(tok, batched=True, remove_columns=["text"]).rename_column("label", "labels")
    args = TrainingArguments(
        output_dir=str(Path(OUTPUTS_TMP_DIR) / "err_export"),
        per_device_eval_batch_size=EVAL_BATCH,
        seed=RANDOM_SEED,
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, processing_class=tokenizer)
    pred = trainer.predict(ds)
    y_true = pred.label_ids
    y_pred = np.argmax(pred.predictions, axis=-1)

    rows = []
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            continue
        rows.append(
            {
                "idx": i,
                "true": LABEL_NAMES[y_true[i]],
                "pred": LABEL_NAMES[y_pred[i]],
                "text": test[i]["text"][:800],
            }
        )
        if len(rows) >= 15:
            break

    out = Path(ROOT) / "report" / "generated"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "error_examples.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    csv_path = out / "error_examples.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "true", "pred", "text"])
        w.writeheader()
        w.writerows(rows)

    print(f"  wrote {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    main()
