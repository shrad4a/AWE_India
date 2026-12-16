# Trains and tests the ERA5 PINN on every year that has both era5_pl_<year>.nc and era5_sl_<year>.nc
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$years = Get-ChildItem data\raw\era5 -Directory | Where-Object { (Test-Path "$($_.FullName)\era5_pl_$($_.Name).nc") -and (Test-Path "$($_.FullName)\era5_sl_$($_.Name).nc") } | ForEach-Object { $_.Name }
if (-not $years) { Write-Host "No complete year found in data\raw\era5\<year>\ (need era5_pl_<year>.nc and era5_sl_<year>.nc)" -ForegroundColor Red; exit 1 }
Write-Host "Years: $years" -ForegroundColor Cyan
& ".venv\Scripts\python.exe" scripts\awe_cli.py era5-pinn --years $years
