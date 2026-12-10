# Live webcam demo of the full proctor (detector + head pose + rules) on this PC.
# Press q in the video window to quit. Events are logged to outputs\proctor_events.csv.
#   .\run_demo_local.ps1                      webcam 0, float models (fast on a PC CPU)
#   .\run_demo_local.ps1 -Source 1            another camera
#   .\run_demo_local.ps1 -Source my_test.mp4  a video file
#   .\run_demo_local.ps1 -Int8                the exact int8 models flashed to the STM32N6
#                                             (about 1 fps on a PC: x86 has no fast int8 path; the N6 NPU does)
param([string]$Source = "0", [switch]$Int8)
$env:TF_CPP_MIN_LOG_LEVEL = '2'
$env:EXAM_WORK_DIR = 'D:\exam_work'
$env:EXAM_OUT_DIR = Join-Path $PSScriptRoot 'outputs'
Set-Location $PSScriptRoot
$exp = Join-Path $PSScriptRoot 'outputs\export'
if ($Int8) {
    & D:\tfx\Scripts\python.exe 07_demo_pc.py --source $Source
} else {
    & D:\tfx\Scripts\python.exe 07_demo_pc.py --source $Source `
        --det (Join-Path $exp 'detector_float32.tflite') --hp (Join-Path $exp 'headpose_float32.tflite')
}
