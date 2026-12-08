<#
.SYNOPSIS
    Launch E-NOSE SIGNAL LAB V2.0 native Rust Desktop GUI (release binary).
#>
param(
    [switch]$Rebuild
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$RustDir = Join-Path $Root "rust"
$ExePath = Join-Path $RustDir "target\release\enose_signal_lab.exe"

if ($Rebuild -or -not (Test-Path $ExePath)) {
    Write-Host "Building release binary enose_signal_lab.exe..." -ForegroundColor Cyan
    $VsVars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if (Test-Path $VsVars) {
        cmd /c "`"$VsVars`" >nul && cd /d `"$RustDir`" && cargo build --release --offline"
    } else {
        Push-Location $RustDir
        cargo build --release --offline
        Pop-Location
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Launching $ExePath ..." -ForegroundColor Green
Push-Location $Root
try {
    & $ExePath
} finally {
    Pop-Location
}
