<#
.SYNOPSIS
    Run all Python (pytest) and Rust (cargo test + clippy) tests for E-NOSE SIGNAL LAB V2.0.
#>
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PyTest = Join-Path $Root ".venv\Scripts\pytest.exe"
$RustDir = Join-Path $Root "rust"

if (-not (Test-Path $PyTest)) {
    throw "Python .venv pytest not found at $PyTest"
}

Write-Host "=== [1/3] Running Python pytest suite ===" -ForegroundColor Cyan
& $PyTest -v (Join-Path $Root "python\tests")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [2/3] Running Rust cargo test & clippy (-D warnings) ===" -ForegroundColor Cyan
$VsVars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if (Test-Path $VsVars) {
    cmd /c "`"$VsVars`" >nul && cd /d `"$RustDir`" && cargo test --offline && cargo clippy --offline -- -D warnings"
} else {
    Push-Location $RustDir
    cargo test --offline
    if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
    cargo clippy --offline -- -D warnings
    Pop-Location
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [3/3] Running Python Validation Center suite ===" -ForegroundColor Cyan
$env:PYTHONPATH = Join-Path $Root "python"
& (Join-Path $Root ".venv\Scripts\python.exe") -c "from enose_lab.validation import run_full_validation_suite; r = run_full_validation_suite(); print('Validation Center:', r['n_passed'], '/', r['n_total'], 'passed'); assert r['all_passed']"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nALL TESTS PASSED!" -ForegroundColor Green
