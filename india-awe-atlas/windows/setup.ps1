# One-time setup (safe to re-run). Creates .venv in the project folder and installs everything.
# All temporary/cache files go to the PROJECT drive (not C:).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$drive = (Get-Item $root).PSDrive.Root
$tmp = Join-Path $drive "piptemp"; $cache = Join-Path $drive "pipcache"
New-Item -ItemType Directory -Force $tmp, $cache | Out-Null
$env:TEMP = $tmp; $env:TMP = $tmp; $env:PIP_CACHE_DIR = $cache

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Cyan
    $py = $null
    foreach ($c in @("py -3.11", "py -3", "python")) {
        try { Invoke-Expression "$c --version" 2>$null | Out-Null; if ($LASTEXITCODE -eq 0) { $py = $c; break } } catch {}
    }
    if (-not $py) { Write-Host "Python not found. Install Python 3.11 from python.org (tick 'Add python.exe to PATH')." -ForegroundColor Red; exit 1 }
    Invoke-Expression "$py -m venv .venv"
}
$vpy = Join-Path $root ".venv\Scripts\python.exe"
Write-Host "Installing packages (first time takes a while)..." -ForegroundColor Cyan
& $vpy -m pip install --upgrade pip
& $vpy -m pip install -r requirements.txt
& $vpy -m pip install -e .
Write-Host "`nSetup complete. Double-click windows\start.bat to open the app." -ForegroundColor Green
