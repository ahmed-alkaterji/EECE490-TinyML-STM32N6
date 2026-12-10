<#
.SYNOPSIS
  One command to put the gesture model on the STM32N6570-DK.

.DESCRIPTION
  1. Checks the tools (model zoo, ST Edge AI Core, STM32CubeIDE, Python).
  2. Adds the gesture print to ST's board application (for laptop music control).
  3. Writes the deployment config with the right paths.
  4. Runs ST's deployment: model -> C code -> build -> flash.

  Before running: board in DEV MODE (both BOOT switches to the RIGHT), STLINK USB-C port connected.
  After it finishes: both BOOT switches to the LEFT, unplug and replug the board.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File deploy_gestures.ps1
  powershell -ExecutionPolicy Bypass -File deploy_gestures.ps1 -ZooPath D:\st\stm32ai-modelzoo-services
  powershell -ExecutionPolicy Bypass -File deploy_gestures.ps1 -DryRun
#>
param(
  [string]$ZooPath = "C:\st_ai\stm32ai-modelzoo-services",
  [string]$ModelPath = "",
  [string]$StEdgeAI = "",
  [string]$CubeIDE = "",
  [string]$Python = "",
  [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Kit = Split-Path -Parent $Here

function Fail($msg) { Write-Host "`nERROR: $msg" -ForegroundColor Red; exit 1 }
function Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }

# ---------------------------------------------------------------- find everything
Step "Checking tools"
if (-not $ModelPath) { $ModelPath = Join-Path $Kit "models\gestures_st_yoloxn_256_int8.tflite" }
if (-not (Test-Path $ModelPath)) { Fail "model not found: $ModelPath" }
if (-not (Test-Path (Join-Path $ZooPath "object_detection\stm32ai_main.py"))) {
  Fail "model zoo not found at $ZooPath (use -ZooPath <folder of stm32ai-modelzoo-services>)"
}

if (-not $StEdgeAI) {
  $c = Get-ChildItem "C:\ST\STEdgeAI\*\Utilities\windows\stedgeai.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
  if ($c) { $StEdgeAI = $c.FullName }
}
if (-not $StEdgeAI -or -not (Test-Path $StEdgeAI)) { Fail "stedgeai.exe not found (use -StEdgeAI <path>)" }

if (-not $CubeIDE) {
  $c = Get-ChildItem "C:\ST\STM32CubeIDE_*\STM32CubeIDE\stm32cubeide.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
  if ($c) { $CubeIDE = $c.FullName }
}
if (-not $CubeIDE -or -not (Test-Path $CubeIDE)) { Fail "stm32cubeide.exe not found (use -CubeIDE <path>)" }

if (-not $Python) {
  $venv = Join-Path $ZooPath "st_zoo\Scripts\python.exe"
  if (Test-Path $venv) { $Python = $venv } else { $Python = "python" }
}

foreach ($p in @($ZooPath, $ModelPath, $StEdgeAI, $CubeIDE)) {
  if ($p -match "\s") { Write-Host "WARNING: path contains a space, ST's tools may fail: $p" -ForegroundColor Yellow }
}
Write-Host "  model zoo : $ZooPath"
Write-Host "  model     : $ModelPath"
Write-Host "  stedgeai  : $StEdgeAI"
Write-Host "  CubeIDE   : $CubeIDE"
Write-Host "  python    : $Python"

# ---------------------------------------------------------------- board application code
Step "Board application code"
$mainC = Join-Path $ZooPath "application_code\object_detection\STM32N6\Application\STM32N6570-DK\Src\main.c"
if (-not (Test-Path $mainC)) {
  Write-Host "  downloading ST's STM32N6 application (git submodule)..."
  if (-not $DryRun) {
    Push-Location $ZooPath
    git submodule update --init application_code/object_detection/STM32N6
    Pop-Location
    if (-not (Test-Path $mainC)) { Fail "submodule download failed; run it by hand in $ZooPath" }
  }
}
if (-not $DryRun) {
  & $Python (Join-Path $Here "apply_firmware_patch.py") $ZooPath
  if ($LASTEXITCODE -ne 0) { Fail "could not add the gesture print to main.c" }
}

# ---------------------------------------------------------------- config
Step "Writing deployment config"
$template = Get-Content (Join-Path $Here "deployment_n6_gestures.yaml") -Raw
$fwd = { param($p) ($p -replace "\\", "/") }
$cfg = $template
$cfg = [regex]::Replace($cfg, "(?m)^(\s*model_path:).*$", "`$1 " + (& $fwd $ModelPath))
$cfg = [regex]::Replace($cfg, "(?m)^(\s*path_to_stedgeai:).*$", "`$1 " + (& $fwd $StEdgeAI))
$cfg = [regex]::Replace($cfg, "(?m)^(\s*path_to_cubeIDE:).*$", "`$1 " + (& $fwd $CubeIDE))
$cfgDir = Join-Path $ZooPath "object_detection\config_file_examples"
$cfgFile = Join-Path $cfgDir "deployment_n6_gestures.yaml"
if ($DryRun) {
  Write-Host $cfg
} else {
  [System.IO.File]::WriteAllText($cfgFile, $cfg)
  Write-Host "  written: $cfgFile"
}

# ---------------------------------------------------------------- deploy
Step "Deploying (convert, build, flash): takes a few minutes"
Write-Host "  Board must be in DEV MODE (both BOOT switches RIGHT) and connected by the STLINK USB-C port."
if ($DryRun) { Write-Host "  (dry run: not deploying)"; exit 0 }
Push-Location (Join-Path $ZooPath "object_detection")
& $Python stm32ai_main.py --config-path ./config_file_examples/ --config-name deployment_n6_gestures.yaml
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { Fail "deployment failed (see the messages above)" }

Write-Host "`nDONE. Now: both BOOT switches to the LEFT, then unplug and replug the board." -ForegroundColor Green
Write-Host "Optional, for fast model switching during the demo:  .\save_build.ps1 -Name gestures"
