# End-to-end test on the 8 held-out MSU OEP exam videos (never used in training), on this PC.
# Uses the float models by default (about 50 ms/frame on a PC; measured int8 accuracy is almost identical).
#   .\run_eval_local.ps1          float models, 5 frames per second of video
#   .\run_eval_local.ps1 -Int8    the exact int8 board models (about 20x slower on a PC CPU)
# Results: printed at the end and saved to outputs\oep_eval.json
param([switch]$Int8, [double]$Fps = 5, [int]$Workers = 4)
$env:TF_CPP_MIN_LOG_LEVEL = '2'
$env:EXAM_WORK_DIR = 'D:\exam_work'
$env:EXAM_OUT_DIR = Join-Path $PSScriptRoot 'outputs'
$env:PYTHONUNBUFFERED = '1'
Set-Location $PSScriptRoot
$exp = Join-Path $PSScriptRoot 'outputs\export'
if ($Int8) {
    & D:\tfx\Scripts\python.exe 09_eval_oep.py --fps $Fps --workers $Workers
} else {
    & D:\tfx\Scripts\python.exe 09_eval_oep.py --fps $Fps --workers $Workers `
        --det (Join-Path $exp 'detector_float32.tflite') --hp (Join-Path $exp 'headpose_float32.tflite')
}
