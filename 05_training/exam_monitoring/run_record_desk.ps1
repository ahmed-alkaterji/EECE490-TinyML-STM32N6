# Guided recording of your desk for fine-tuning the detector (see 13_record_desk.py).
#   .\run_record_desk.ps1 -Session home_day          first session
#   .\run_record_desk.ps1 -Session home_lamp         another place / light
#   .\run_record_desk.ps1 -Session lab -Cam 1        external webcam
param([string]$Session = ("session_" + (Get-Date -Format "yyyyMMdd_HHmm")), [int]$Cam = 0)
$env:EXAM_WORK_DIR = 'D:\exam_work'
$env:EXAM_OUT_DIR = Join-Path $PSScriptRoot 'outputs'
Set-Location $PSScriptRoot
& D:\tfx\Scripts\python.exe 13_record_desk.py --cam $Cam --session $Session
