# Windows: start backend (API + built UI) on http://127.0.0.1:8000
# Usage:  powershell -ExecutionPolicy Bypass -File run.ps1        (add -Rebuild to rebuild the UI)
param([switch]$Rebuild)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    python -m venv .venv
    & $py -m pip install --upgrade pip
    & $py -m pip install -r backend\requirements.txt
}
if ($Rebuild -or -not (Test-Path 'frontend\dist')) {
    Push-Location frontend
    npm install
    npm run build
    Pop-Location
}
# optional AI model for 'AI elements' (MobileSAM, ~44 MB, downloaded once; the app also works without it)
if (-not (Test-Path 'backend\models\mobile_sam_image_encoder.onnx')) {
    try { & $py -m pip install -q onnxruntime; & $py backend\tools\get_sam.py } catch { Write-Host 'SAM model not installed (optional)' }
}
$port = if ($env:PORT) { $env:PORT } else { '8000' }
Write-Host "AI Embroidery Studio -> http://127.0.0.1:$port"
& $py -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port $port
