<#
.SYNOPSIS
  Save the binaries of the model that was just deployed, so it can be re-flashed in about a minute.

.DESCRIPTION
  After ST's deployment script has flashed a model (ours or a teammate's object-detection model),
  run this to copy the three binaries it flashed into demo_builds\<Name>\:
    - application (signed)            -> external flash 0x70100000
    - model weights (Neural-ART blob) -> external flash 0x70380000
    - ecblob (if the build made one)  -> external flash 0x71380000
  The first-stage bootloader (FSBL) is the same for every model and is saved once.
  Later, flash_build.ps1 -Name <Name> puts that model back on the board without rebuilding.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File save_build.ps1 -Name gestures
  powershell -ExecutionPolicy Bypass -File save_build.ps1 -Name proctor
#>
param(
  [Parameter(Mandatory = $true)][string]$Name,
  [string]$ZooPath = "C:\st_ai\stm32ai-modelzoo-services"
)
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Kit = Split-Path -Parent $Here
function Fail($msg) { Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }

$app = Join-Path $ZooPath "application_code\object_detection\STM32N6"
if (-not (Test-Path $app)) { Fail "ST application not found: $app (use -ZooPath)" }

function Find-One($folder, $filter) {
  $f = Get-ChildItem -Path $folder -Recurse -Filter $filter -ErrorAction SilentlyContinue |
       Sort-Object LastWriteTime -Descending | Select-Object -First 1
  return $f
}

$appBin  = Find-One (Join-Path $app "Application\STM32N6570-DK") "*_signed.bin"
$weights = Find-One (Join-Path $app "Model\STM32N6570-DK") "network_atonbuf.xSPI2.bin"
$ecblob  = Find-One (Join-Path $app "Application\STM32N6570-DK") "ecblob.bin"
$fsbl    = Find-One (Join-Path $app "FSBL") "ai_fsbl.hex"
if (-not $appBin)  { Fail "signed application (*_signed.bin) not found: deploy the model first" }
if (-not $weights) { Fail "weights (network_atonbuf.xSPI2.bin) not found: deploy the model first" }

$out = Join-Path $Kit "demo_builds\$Name"
New-Item -ItemType Directory -Force $out | Out-Null
Copy-Item $appBin.FullName (Join-Path $out "app_signed.bin") -Force
Copy-Item $weights.FullName (Join-Path $out "weights.bin") -Force
$items = @(
  @{ file = "app_signed.bin"; address = "0x70100000" },
  @{ file = "weights.bin";    address = "0x70380000" }
)
if ($ecblob -and $ecblob.Length -gt 0) {
  Copy-Item $ecblob.FullName (Join-Path $out "ecblob.bin") -Force
  $items += @{ file = "ecblob.bin"; address = "0x71380000" }
}
if ($fsbl) { Copy-Item $fsbl.FullName (Join-Path $Kit "demo_builds\ai_fsbl.hex") -Force }

$manifest = @{ name = $Name; saved = (Get-Date -Format s); files = $items }
$manifest | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 (Join-Path $out "manifest.json")

Write-Host "Saved '$Name' to $out" -ForegroundColor Green
Get-ChildItem $out | ForEach-Object { Write-Host ("  {0,-16} {1,10:N0} bytes  {2}" -f $_.Name, $_.Length, $_.LastWriteTime) }
Write-Host "Check the dates: they should be from the deployment you just ran."
