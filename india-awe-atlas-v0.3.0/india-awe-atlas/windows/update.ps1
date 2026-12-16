# Installs the newest india-awe-atlas-v*.zip from your Downloads folder over this project.
# Keeps .venv, data and outputs untouched.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$zip = Get-ChildItem "$HOME\Downloads\india-awe-atlas-v*.zip" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $zip) { Write-Host "No india-awe-atlas-v*.zip found in Downloads." -ForegroundColor Red; exit 1 }
Write-Host "Updating from $($zip.Name)" -ForegroundColor Cyan
$drive = (Get-Item $root).PSDrive.Root
$tmp = Join-Path $drive "awe-update"
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
Expand-Archive -Path $zip.FullName -DestinationPath $tmp -Force
$src = Join-Path $tmp "india-awe-atlas"
foreach ($d in "src","scripts","app","tests","configs","docs","windows",".streamlit") { Copy-Item (Join-Path $src $d) $root -Recurse -Force }
Get-ChildItem $src -File | Copy-Item -Destination $root -Force
Remove-Item $tmp -Recurse -Force
& (Join-Path $root ".venv\Scripts\python.exe") -m pip install -e $root --quiet
Write-Host "Updated to $($zip.Name)." -ForegroundColor Green
