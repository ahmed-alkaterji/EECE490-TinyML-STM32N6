# Flash the exam-proctor detector app to the STM32N6570-DK (board must be in DEV MODE: BOOT1 = H).
# 1) FSBL (first-stage boot loader)  2) network weights at 0x71000000  3) signed application at 0x70100000
# The weights address is set by the memory pool used when the network was compiled: ST Edge AI Developer
# Cloud (default profile) puts octoFlash at 0x71000000 (ST's repo script uses 0x70380000 with its own mpool).
# Check "octoFlash [...]" in network_generate_report.txt if you regenerate the network.
# Afterwards: set BOOT1 back to L (boot from flash) and power-cycle the board.
param([switch]$AppOnly, [switch]$WeightsOnly)   # -AppOnly / -WeightsOnly: reflash just that part
$ErrorActionPreference = 'Stop'
$bin  = 'C:\Users\Ahmad\Desktop\490 YASSER\STM32CubeIDE_1.17.0\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.win32_2.2.0.202409170845\tools\bin'
$cli  = Join-Path $bin 'STM32_Programmer_CLI.exe'
$el   = Join-Path $bin 'ExternalLoader\MX66UW1G45G_STM32N6570-DK.stldr'
$root = 'C:\n6\STM32N6-GettingStarted-ObjectDetection-main'
$fsbl = Join-Path $root 'FSBL\ai_fsbl.hex'
$nn   = Join-Path $root 'Model\STM32N6570-DK\network_data.hex'
$app  = Join-Path $root 'Application\STM32N6570-DK\build\Application\STM32N6570-DK\Project_sign.bin'
if (-not (Test-Path $el)) { $el = (Get-ChildItem $bin -Recurse -Filter 'MX66UW1G45G_STM32N6570-DK.stldr' | Select-Object -First 1).FullName }

function Write-Board([string[]]$a, [string]$what) {
    Write-Host "`n=== $what ===" -ForegroundColor Cyan
    & $cli -c port=SWD mode=HOTPLUG -el $el -hardRst @a
    if ($LASTEXITCODE -ne 0) { throw "flashing '$what' failed (exit $LASTEXITCODE). Is the board in DEV MODE (BOOT1 = H) and was it power-cycled?" }
}

if (-not $AppOnly -and -not $WeightsOnly) { Write-Board @('-w', $fsbl) '1/3 FSBL boot loader' }
if (-not $AppOnly) { Write-Board @('-w', $nn) '2/3 detector weights (network_data.hex @ 0x71000000)' }
if (-not $WeightsOnly) { Write-Board @('-w', $app, '0x70100000') '3/3 application (Project_sign.bin @ 0x70100000)' }
Write-Host "`nDONE. Now: set BOOT1 back to L (both switches left), then unplug and replug the USB cable." -ForegroundColor Green
