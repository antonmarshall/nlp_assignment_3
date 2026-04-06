from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from pathlib import Path
from datasets import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from src.config import (
    EVAL_BATCH,
    GEN_DIR,
    LENGTH_BINS,
    MASK_KEYWORDS,
    MASK_TOKEN,
    MAX_LENGTH,
    OUTPUTS_DIR,
    OUTPUTS_TMP_DIR,
    RANDOM_SEED,
)
from src.hf_splits import csv_splits_exist, csv_splits_to_hf
from src.metrics_utils import compute_metrics_np
from src.seed_utils import set_seed


def mask_keywords(text: str) -> str:
    out = text
    for kw in MASK_KEYWORDS:
        pat = re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
        out = pat.sub(MASK_TOKEN, out)
    return out


def word_len(text: str) -> int:
    return len(text.split())


def main() -> None:
    set_seed(RANDOM_SEED)
    ckpt = Path(OUTPUTS_DIR) / "roberta_ag_news" / "checkpoint-best"
    if not ckpt.exists():
        raise SystemExit("Train RoBERTa first (scripts/train_roberta.py).")
    if not csv_splits_exist():
        raise SystemExit("Run scripts/prepare_data.py first.")

    print("Slice eval (masking + length bins) on RoBERTa checkpoint...")
    ds = csv_splits_to_hf()
    test = ds["test"]

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))

    def tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )

    base = test.map(tok, batched=True, remove_columns=["text"]).rename_column("label", "labels")

    args = TrainingArguments(
        output_dir=str(Path(OUTPUTS_TMP_DIR) / "slice_eval"),
        per_device_eval_batch_size=EVAL_BATCH,
        seed=RANDOM_SEED,
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, processing_class=tokenizer)

    def run_predict(ds_in):
        pred = trainer.predict(ds_in)
        y = pred.label_ids
        p = np.argmax(pred.predictions, axis=-1)
        return compute_metrics_np(y, p)

    baseline = run_predict(base)

    masked_texts = [mask_keywords(t) for t in test["text"]]
    masked_ds = Dataset.from_dict({"text": masked_texts, "label": test["label"]})
    masked_tok = masked_ds.map(tok, batched=True, remove_columns=["text"]).rename_column("label", "labels")
    masked_metrics = run_predict(masked_tok)

    lengths = [word_len(t) for t in test["text"]]
    bucket_metrics = []
    for lo, hi in LENGTH_BINS:
        idx = [i for i, n in enumerate(lengths) if lo <= n < hi]
        label_hi = "inf" if hi >= 10**8 else str(hi)
        name = f"{lo}–{label_hi} words"
        if not idx:
            bucket_metrics.append({"bucket": name, "n": 0, "accuracy": float("nan"), "macro_f1": float("nan")})
            continue
        sub = test.select(idx)
        sub_tok = sub.map(tok, batched=True, remove_columns=["text"]).rename_column("label", "labels")
        m = run_predict(sub_tok)
        bucket_metrics.append({"bucket": name, "n": len(idx), **m})

    drop_acc = baseline["accuracy"] - masked_metrics["accuracy"]

    payload = {
        "baseline_test_roberta": baseline,
        "keyword_masking": {
            "keywords": list(MASK_KEYWORDS),
            "mask_token": MASK_TOKEN,
            "metrics": masked_metrics,
            "delta_accuracy": drop_acc,
            "delta_macro_f1": baseline["macro_f1"] - masked_metrics["macro_f1"],
        },
        "length_buckets": bucket_metrics,
    }

    out_path = Path(OUTPUTS_DIR) / "roberta_ag_news" / "slice_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    Path(GEN_DIR).mkdir(parents=True, exist_ok=True)
    with open(Path(GEN_DIR) / "slice_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"  baseline test acc: {baseline['accuracy']:.4f}; masked acc: {masked_metrics['accuracy']:.4f}")
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
