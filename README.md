# AG News Assignment 3

This repo contains the Assignment 3 transformer pipeline for AG News.
Main scripts are in `scripts/`.

## Setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.4.1+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

Quick CPU run (recommended):

```powershell
$env:A3_QUICK_CPU="1"
$env:A3_NO_FP16="1"
.\.venv\Scripts\python.exe scripts\prepare_data.py
.\.venv\Scripts\python.exe scripts\train_roberta.py
.\.venv\Scripts\python.exe scripts\plot_confusion_matrix.py
.\.venv\Scripts\python.exe scripts\eval_slices.py
.\.venv\Scripts\python.exe scripts\export_error_examples.py
.\.venv\Scripts\python.exe scripts\cleanup_tmp.py
```

Tiny smoke test:

```powershell
$env:A3_TINY="1"
.\.venv\Scripts\python.exe scripts\train_roberta.py
```

## Outputs

- `outputs/roberta_ag_news/metrics.json`
- `outputs/roberta_ag_news/slice_metrics.json`
- `report/generated/error_examples.csv`
- `report/generated/error_examples.json`
- `report/figures/confusion_matrix_test.png`

For A1/A2 comparison values, edit `report/generated/a1_a2_metrics.json` manually from your Assignment 1/2 results.
