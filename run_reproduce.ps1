Set-Location $PSScriptRoot
$Py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }
& $Py scripts\prepare_data.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# CPU-friendly defaults (DistilBERT, subset, step cap). For full roberta-base: remove these two lines.
$env:A3_QUICK_CPU = "1"
$env:A3_NO_FP16 = "1"
& $Py scripts\train_roberta.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py scripts\plot_confusion_matrix.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py scripts\eval_slices.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py scripts\export_error_examples.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py scripts\cleanup_tmp.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Done. If needed: edit report/generated/a1_a2_metrics.json and finalize report text in Prism."
