# Guided mock exam that measures the proctor running ON THE BOARD (see 12_board_test.py).
#   .\run_board_test.ps1                          baseline test, all 9 actions, each twice (~12 min)
#   .\run_board_test.ps1 -Tag own_data            same test after retraining with your own data
#   .\run_board_test.ps1 -Skip person,earbuds     leave out actions you cannot do
param([string]$Tag = "baseline", [string]$Port = "auto", [string[]]$Skip = @(), [int]$Repeats = 2)
$env:EXAM_WORK_DIR = 'D:\exam_work'
$env:EXAM_OUT_DIR = Join-Path $PSScriptRoot 'outputs'
Set-Location $PSScriptRoot
$a = @('12_board_test.py', '--port', $Port, '--tag', $Tag, '--repeats', $Repeats)
if ($Skip.Count) { $a += '--skip'; $a += $Skip }
& D:\tfx\Scripts\python.exe @a
