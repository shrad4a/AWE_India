# Opens the India AWE Atlas app in your browser (http://localhost:8501).
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path ".venv\Scripts\streamlit.exe")) { Write-Host "Run windows\setup.bat first." -ForegroundColor Red; exit 1 }
& ".venv\Scripts\streamlit.exe" run app\Home.py
