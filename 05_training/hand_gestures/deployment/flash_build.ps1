<#
.SYNOPSIS
  Switch the model on the STM32N6570-DK in about a minute, from binaries saved by save_build.ps1.

.DESCRIPTION
  Programs the saved application + weights into the board's external flash with
  STM32CubeProgrammer, without converting or rebuilding anything.

  Before: both BOOT switches to the RIGHT (dev mode), STLINK USB-C connected.
  After:  both BOOT switches to the LEFT, unplug and replug the board.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File flash_build.ps1 -List
  powershell -ExecutionPolicy Bypass -File flash_build.ps1 -Name proctor
  powershell -ExecutionPolicy Bypass -File flash_build.ps1 -Name gestures -WithFsbl
#>
param(
  [string]$Name = "",
  [switch]$List,
  [switch]$WithFsbl,
  [string]$Programmer = "",
  [string]$Loader = ""
)
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Builds = Join-Path (Split-Path -Parent $Here) "demo_builds"
function Fail($msg) { Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }

if ($List -or -not $Name) {
  Write-Host "Saved builds in ${Builds}:"
  Get-ChildItem $Builds -Directory -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $($_.Name)" }
  if (-not $Name) { exit 0 }
}

$dir = Join-Path $Builds $Name
$manifestFile = Join-Path $dir "manifest.json"
if (-not (Test-Path $manifestFile)) { Fail "no saved build '$Name' (run save_build.ps1 -Name $Name after deploying it)" }
$manifest = Get-Content $manifestFile -Raw | ConvertFrom-Json

# STM32CubeProgrammer CLI: standalone install, or the copy inside STM32CubeIDE
if (-not $Programmer) {
  $cands = @("C:\Program Files\STMicroelectronics\STM32Cube\STM32CubeProgrammer\bin\STM32_Programmer_CLI.exe")
  $cands += (Get-ChildItem "C:\ST\STM32CubeIDE_*\STM32CubeIDE\plugins\*cubeprogrammer*\tools\bin\STM32_Programmer_CLI.exe" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
  foreach ($c in $cands) { if (Test-Path $c) { $Programmer = $c; break } }
}
if (-not $Programmer -or -not (Test-Path $Programmer)) { Fail "STM32_Programmer_CLI.exe not found (use -Programmer <path>)" }
if (-not $Loader) {
  $Loader = Join-Path (Split-Path -Parent $Programmer) "ExternalLoader\MX66UW1G45G_STM32N6570-DK.stldr"
}
if (-not (Test-Path $Loader)) { Fail "external flash loader not found: $Loader (use -Loader <path to MX66UW1G45G_STM32N6570-DK.stldr>)" }

function Write-Flash($file, $address) {
  Write-Host "  writing $(Split-Path -Leaf $file) $address ..."
  $cliArgs = @("-c", "port=SWD", "mode=HOTPLUG", "-el", $Loader, "-hardRst", "-w", $file)
  if ($address) { $cliArgs += $address }
  & $Programmer @cliArgs | Out-Host
  if ($LASTEXITCODE -ne 0) { Fail "programming $file failed: is the board in DEV MODE (BOOT switches RIGHT) and connected?" }
}

$t0 = Get-Date
Write-Host "Flashing '$Name' (board must be in DEV MODE: both BOOT switches RIGHT)" -ForegroundColor Cyan
if ($WithFsbl) {
  $fsbl = Join-Path $Builds "ai_fsbl.hex"
  if (-not (Test-Path $fsbl)) { Fail "ai_fsbl.hex not saved yet" }
  Write-Flash $fsbl $null
}
foreach ($item in $manifest.files) {
  Write-Flash (Join-Path $dir $item.file) $item.address
}
$secs = [int]((Get-Date) - $t0).TotalSeconds
Write-Host "`nDone in $secs s. Now: both BOOT switches LEFT, unplug and replug the board." -ForegroundColor Green
