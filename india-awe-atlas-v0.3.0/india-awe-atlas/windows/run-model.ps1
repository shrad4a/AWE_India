# Trains the PINN on IGRA, then computes the India AWE map from the NIWE file in data\raw\niwe.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = ".venv\Scripts\python.exe"
Write-Host "1/3 Checking NIWE file" -ForegroundColor Cyan
& $py scripts\awe_cli.py niwe-info
Write-Host "2/3 Training PINN (with leave-stations-out cross-validation)" -ForegroundColor Cyan
& $py scripts\awe_cli.py pinn-train
Write-Host "3/3 Computing India map" -ForegroundColor Cyan
& $py scripts\awe_cli.py atlas --profile pinn
Write-Host "Done. Double-click start.bat and open 'AWE Site Map'." -ForegroundColor Green
