# Downloads IGRA radiosonde data for all active Indian stations and builds the PINN training table.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
& ".venv\Scripts\python.exe" scripts\awe_cli.py igra-india
