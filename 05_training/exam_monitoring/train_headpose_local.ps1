# Finish head-pose training on this PC's GPU (Keras on the PyTorch backend), with a live progress bar.
# Continues from D:\exam_out\headpose_best.keras at the epoch after the last one in headpose_log.csv.
$env:KERAS_BACKEND = 'torch'
$env:TF_CPP_MIN_LOG_LEVEL = '2'
$env:EXAM_WORK_DIR = 'D:\exam_work'
$env:EXAM_OUT_DIR = 'D:\exam_out'
$env:PYTHONUNBUFFERED = '1'
Set-Location $PSScriptRoot
& D:\tfx\Scripts\python.exe 05_train_headpose.py --resume --progress
Write-Host "`nTraining finished (exit $LASTEXITCODE)."
