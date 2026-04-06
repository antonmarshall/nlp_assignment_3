import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
from datasets import DatasetDict
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.config import (
    EVAL_BATCH,
    GEN_DIR,
    LR,
    MAX_LENGTH,
    MODEL_NAME,
    NUM_EPOCHS,
    NUM_LABELS,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TRAIN_BATCH,
    WEIGHT_DECAY,
)
from src.hf_splits import csv_splits_exist, csv_splits_to_hf
from src.metrics_utils import compute_metrics_np, confusion_np
from src.seed_utils import set_seed


def stratified_subsample_by_label(dataset, max_samples: int, seed: int, label_column: str):
    """Balanced subsample using integer labels in `label_column` (e.g. \"label\" or \"labels\")."""
    labels = list(dataset[label_column])
    by_l = defaultdict(list)
    for i, y in enumerate(labels):
        by_l[int(y)].append(i)
    rng = np.random.default_rng(seed)
    classes = sorted(by_l.keys())
    n_c = len(classes)
    base, extra = divmod(max_samples, n_c)
    idx = []
    for j, c in enumerate(classes):
        pool = by_l[c]
        want = base + (1 if j < extra else 0)
        want = min(want, len(pool))
        pick = rng.choice(len(pool), size=want, replace=False)
        idx.extend(pool[int(pi)] for pi in pick)
    rng.shuffle(idx)
    return dataset.select(idx)


def stratified_subsample_train(dataset, max_samples: int, seed: int):
    return stratified_subsample_by_label(dataset, max_samples, seed, "label")


def main():
    set_seed(RANDOM_SEED)
    if not csv_splits_exist():
        raise SystemExit("Missing data/*.csv — run scripts/prepare_data.py first")

    tiny = os.environ.get("A3_TINY", "").strip().lower() in ("1", "true", "yes")
    quick_cpu = tiny or os.environ.get("A3_QUICK_CPU", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    model_name = os.environ.get("A3_MODEL", MODEL_NAME).strip()
    max_length = int(os.environ.get("A3_MAX_LENGTH", str(MAX_LENGTH)))
    tb_env = os.environ.get("A3_TRAIN_BATCH", "").strip()
    eb_env = os.environ.get("A3_EVAL_BATCH", "").strip()
    train_batch = int(tb_env) if tb_env else TRAIN_BATCH
    eval_batch = int(eb_env) if eb_env else EVAL_BATCH

    max_steps = os.environ.get("A3_MAX_STEPS", "").strip()
    max_steps = int(max_steps) if max_steps else None
    train_cap = os.environ.get("A3_TRAIN_MAX_SAMPLES", "").strip()
    train_cap = int(train_cap) if train_cap else None

    if tiny:
        model_name = os.environ.get(
            "A3_MODEL", "google/bert_uncased_L-2_H-128_A-2"
        ).strip()
        max_length = int(os.environ.get("A3_MAX_LENGTH", "64"))
        _tcs = os.environ.get("A3_TRAIN_MAX_SAMPLES", "").strip()
        train_cap = int(_tcs) if _tcs else 1024
        _ms = os.environ.get("A3_MAX_STEPS", "").strip()
        max_steps = int(_ms) if _ms else 50
        if not tb_env:
            train_batch = 32
        if not eb_env:
            eval_batch = 48
        print(
            "A3_TINY=1: %s, max_length=%d, train_cap=%d, max_steps=%d (few minutes on CPU)"
            % (model_name, max_length, train_cap, max_steps)
        )
        print("  For a stronger but still fast run: A3_QUICK_CPU=1 only. For roberta-base + full data use GPU.")
    elif quick_cpu:
        model_name = os.environ.get("A3_MODEL", "distilbert-base-uncased").strip()
        max_length = int(os.environ.get("A3_MAX_LENGTH", "96"))
        _tcs = os.environ.get("A3_TRAIN_MAX_SAMPLES", "").strip()
        train_cap = int(_tcs) if _tcs else 2048
        if max_steps is None:
            _ms = os.environ.get("A3_MAX_STEPS", "").strip()
            max_steps = int(_ms) if _ms else 100
        if not tb_env:
            train_batch = 32
        if not eb_env:
            eval_batch = 48
        print(
            "A3_QUICK_CPU=1: %s, max_length=%d, train_cap=%d, max_steps=%d (typical ~5–15 min on CPU)"
            % (model_name, max_length, train_cap, max_steps)
        )
        print("  Even faster smoke test: A3_TINY=1. Full roberta-base: GPU or Colab.")

    use_cuda = torch.cuda.is_available()
    if not use_cuda and max_steps is None and not quick_cpu:
        print(
            "Tip: full roberta-base on 108k rows is very slow on CPU (many hours). "
            "Use A3_QUICK_CPU=1 (DistilBERT, ~5–15 min) or A3_TINY=1 (tiny BERT, minutes), or use GPU.",
            flush=True,
        )

    print("Loading splits from CSV (same as A1/A2)...")
    ds = csv_splits_to_hf()
    if train_cap is not None and len(ds["train"]) > train_cap:
        ds = DatasetDict(
            train=stratified_subsample_train(ds["train"], train_cap, RANDOM_SEED),
            dev=ds["dev"],
            test=ds["test"],
        )
        print(f"  training on {len(ds['train'])} stratified train rows (cap={train_cap})")

    # A3_TINY: use slow BertTokenizer (reliable on Windows; AutoTokenizer can pick a broken fast path).
    if tiny:
        low = model_name.lower()
        if "distilbert" in low:
            from transformers import DistilBertTokenizer

            tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        elif "roberta" in low:
            from transformers import RobertaTokenizer

            tokenizer = RobertaTokenizer.from_pretrained(model_name)
        else:
            tokenizer = BertTokenizer.from_pretrained(model_name)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    tokenized = ds.map(tok, batched=True, remove_columns=["text"])
    tokenized = tokenized.rename_column("label", "labels")

    dev_for_trainer = tokenized["dev"]
    if quick_cpu:
        _des = os.environ.get("A3_DEV_EVAL_SAMPLES", "").strip()
        dev_cap = int(_des) if _des else (384 if tiny else 512)
        dev_cap = min(dev_cap, len(tokenized["dev"]))
        dev_for_trainer = stratified_subsample_by_label(
            tokenized["dev"], dev_cap, RANDOM_SEED, "labels"
        )
        print(
            f"  dev eval during training: {len(dev_for_trainer)} rows "
            "(final dev/test metrics: full splits unless A3_FINAL_METRICS_CAP is set)"
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=NUM_LABELS
    )

    def hf_metrics(eval_pred):
        logits, labels = eval_pred
        pred = np.argmax(logits, axis=-1)
        return compute_metrics_np(labels, pred)

    out = Path(OUTPUTS_DIR) / "roberta_ag_news"
    out.mkdir(parents=True, exist_ok=True)

    epochs = int(os.environ.get("A3_ROBERTA_EPOCHS", NUM_EPOCHS))
    fp16 = use_cuda and os.environ.get("A3_NO_FP16", "") != "1"

    common_kw = dict(
        output_dir=str(out),
        learning_rate=LR,
        per_device_train_batch_size=train_batch,
        per_device_eval_batch_size=eval_batch,
        weight_decay=WEIGHT_DECAY,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=RANDOM_SEED,
        fp16=fp16,
        report_to=[],
    )

    if max_steps is not None:
        if quick_cpu and os.environ.get("A3_EVAL_END_ONLY", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            eval_steps = max_steps
        elif quick_cpu:
            # Cheap dev passes (dev is subsampled above)
            eval_steps = max(20, min(max_steps // 2, 80))
        else:
            eval_steps = max(50, min(max_steps // 3, 200))
        args = TrainingArguments(
            **common_kw,
            max_steps=max_steps,
            eval_strategy="steps",
            eval_steps=eval_steps,
            save_strategy="steps",
            save_steps=eval_steps,
            logging_steps=min(100, eval_steps),
        )
    else:
        args = TrainingArguments(
            **common_kw,
            num_train_epochs=epochs,
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_steps=200,
        )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=dev_for_trainer,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=hf_metrics,
    )

    print("Training...")
    trainer.train()

    def eval_split(name: str, split_ds):
        pred = trainer.predict(split_ds)
        logits = pred.predictions
        labels = pred.label_ids
        y_pred = np.argmax(logits, axis=-1)
        metrics = compute_metrics_np(labels, y_pred)
        metrics["split"] = name
        return metrics, y_pred, labels

    dev_eval_ds = tokenized["dev"]
    test_eval_ds = tokenized["test"]
    _fmc = os.environ.get("A3_FINAL_METRICS_CAP", "").strip()
    metrics_on_subsample = False
    if (quick_cpu or tiny) and _fmc:
        cap = int(_fmc)
        dev_eval_ds = stratified_subsample_by_label(
            tokenized["dev"],
            min(cap, len(tokenized["dev"])),
            RANDOM_SEED + 1,
            "labels",
        )
        test_eval_ds = stratified_subsample_by_label(
            tokenized["test"],
            min(cap, len(tokenized["test"])),
            RANDOM_SEED + 2,
            "labels",
        )
        metrics_on_subsample = True
        print(
            f"  A3_FINAL_METRICS_CAP={cap}: final predict on subsets "
            f"(dev n={len(dev_eval_ds)}, test n={len(test_eval_ds)}). "
            "Unset for full dev/test (slower; use for final report numbers)."
        )

    dev_m, _, _ = eval_split("dev", dev_eval_ds)
    test_m, y_test_pred, y_test_true = eval_split("test", test_eval_ds)
    cm_test = confusion_np(y_test_true, y_test_pred).tolist()

    payload = {
        "model": model_name,
        "seed": RANDOM_SEED,
        "max_length": max_length,
        "lr": LR,
        "train_batch": train_batch,
        "epochs": epochs if max_steps is None else None,
        "max_steps": max_steps,
        "train_rows_used": len(tokenized["train"]),
        "quick_cpu_preset": quick_cpu,
        "tiny_preset": tiny,
        "final_metrics_subsampled": metrics_on_subsample,
        "final_metrics_cap": int(_fmc) if _fmc else None,
        "dev_rows_in_reported_metrics": len(dev_eval_ds),
        "test_rows_in_reported_metrics": len(test_eval_ds),
        "dev": dev_m,
        "test": test_m,
        "confusion_matrix_test": cm_test,
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    trainer.save_model(str(out / "checkpoint-best"))
    tokenizer.save_pretrained(str(out / "checkpoint-best"))

    Path(GEN_DIR).mkdir(parents=True, exist_ok=True)
    with open(Path(GEN_DIR) / "roberta_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"  Test accuracy: {payload['test']['accuracy']:.4f}, macro-F1: {payload['test']['macro_f1']:.4f}"
    )
    print("Done. Check outputs/roberta_ag_news/")


if __name__ == "__main__":
    main()
