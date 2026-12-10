# Put one of the team's three projects on the STM32N6570-DK (no build needed).
#
#   .\switch_model.ps1 exam_monitoring      detector + head pose + alerts   (~70 s)
#   .\switch_model.ps1 hand_gestures        gestures -> music control       (~25 s)
#   .\switch_model.ps1 road_detection       person/bicycle/car/motorcycle/bus/truck (~25 s)
#
# Options:
#   -Fsbl         also write the first-stage boot loader (needed once on a new board)
#   -AppOnly      write only the application (the weights of this project are already on the board)
#   -Programmer   folder that holds STM32_Programmer_CLI.exe (found automatically otherwise)
#   -DryRun       print the commands, do nothing
#
# BEFORE: unplug the board, BOOT1 to the RIGHT (BOOT0 stays LEFT), plug in   = development mode
# AFTER:  unplug the board, BOOT1 to the LEFT, plug in                        = boot from flash
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('exam_monitoring', 'hand_gestures', 'road_detection')][string]$Name,
    [switch]$Fsbl, [switch]$AppOnly, [string]$Programmer, [switch]$DryRun
)
$ErrorActionPreference = 'Stop'

function Find-Programmer {
    $cands = @()
    $cmd = Get-Command STM32_Programmer_CLI.exe -ErrorAction SilentlyContinue
    if ($cmd) { $cands += (Split-Path $cmd.Source) }
    $cands += "$env:ProgramFiles\STMicroelectronics\STM32Cube\STM32CubeProgrammer\bin"
    # STM32CubeIDE ships its own CubeProgrammer as a plugin
    $ide = 'STM32CubeIDE*\STM32CubeIDE\plugins\*externaltools.cubeprogrammer*\tools\bin'
    foreach ($root in @('C:\ST', "$env:ProgramFiles\STMicroelectronics", 'C:\', "$env:USERPROFILE\Desktop",
                        "$env:USERPROFILE\Desktop\*", "$env:USERPROFILE\Downloads", "$env:USERPROFILE\Downloads\*")) {
        $cands += Resolve-Path "$root\$ide" -ErrorAction SilentlyContinue | ForEach-Object Path
    }
    foreach ($c in $cands) { if ($c -and (Test-Path "$c\STM32_Programmer_CLI.exe")) { return $c } }
    return $null
}

if (-not $Programmer) { $Programmer = Find-Programmer }
if (-not $Programmer -or -not (Test-Path "$Programmer\STM32_Programmer_CLI.exe")) {
    Write-Host "STM32_Programmer_CLI.exe not found. Pass -Programmer <folder>, e.g. the CubeIDE folder" -ForegroundColor Red
    Write-Host "  ...\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.win32_*\tools\bin" -ForegroundColor Red
    exit 1
}
$CLI = "$Programmer\STM32_Programmer_CLI.exe"
$EL  = "$Programmer\ExternalLoader\MX66UW1G45G_STM32N6570-DK.stldr"
$dir = Join-Path (Split-Path $PSScriptRoot) "01_ready_to_flash\$Name"
Write-Host "Programmer: $CLI"
Write-Host "Files:      $dir"

function Flash([string[]]$what, [string]$label) {
    Write-Host "`n=== $label ===" -ForegroundColor Cyan
    $args = @('-c', 'port=SWD', 'mode=HOTPLUG', '-el', $EL, '-hardRst', '-w') + $what
    if ($DryRun) { Write-Host "& `"$CLI`" $($args -join ' ')"; return }
    & $CLI @args | Select-String 'Error|complete|Time elapsed' | ForEach-Object { $_.Line }
    if ($LASTEXITCODE -ne 0) { Write-Host 'FAILED. Is the board in development mode (BOOT1 right) and was it replugged?' -ForegroundColor Red; exit 1 }
}

$t0 = Get-Date
if ($Fsbl)         { Flash @("$dir\ai_fsbl.hex") 'boot loader (FSBL)' }
if (-not $AppOnly) { Flash @("$dir\network_data.hex") 'model weights -> 0x71000000' }
Flash @("$dir\app_signed.bin", '0x70100000') 'application -> 0x70100000'
Write-Host ("`nDONE '{0}' in {1:N0} s. Now: unplug, BOOT1 LEFT, plug in." -f $Name, ((Get-Date) - $t0).TotalSeconds) -ForegroundColor Green
