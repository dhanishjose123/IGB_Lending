# Runs the nine ceiling-grid cells one after the other (made by make_stage0a_ceilgrid.py).   powershell -NoProfile -ExecutionPolicy Bypass -File utilbandit\run_stage0a_ceilgrid_all.ps1 -Workers 30 -Seeds "30101"
param([int]$Workers = 30, [string]$Seeds = "30101 30102 30103")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
foreach ($s in @("run_stage0a_ceilgrid_n3t20.ps1","run_stage0a_ceilgrid_n3t75.ps1","run_stage0a_ceilgrid_n3t125.ps1","run_stage0a_ceilgrid_n5t20.ps1","run_stage0a_ceilgrid_n5t75.ps1","run_stage0a_ceilgrid_n5t125.ps1","run_stage0a_ceilgrid_n10t20.ps1","run_stage0a_ceilgrid_n10t75.ps1","run_stage0a_ceilgrid_n10t125.ps1")) {
    Write-Host "=== $s ==="
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $here $s) -Workers $Workers -Seeds $Seeds
}
