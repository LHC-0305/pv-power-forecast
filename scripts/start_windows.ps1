# One-click Windows bootstrap & launcher for PV Power Forecast (handles uv venv without pip).
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPy)) {
    Write-Host "[1/3] Creating local virtual environment .venv ..." -ForegroundColor Cyan
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        & py -3.11 -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { & py -3 -m venv $VenvDir }
    } else {
        & python -m venv $VenvDir
    }
}

# Ensure pip exists (uv-created venvs omit pip by default).
& $VenvPy -m pip --version *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[1/3] Bootstrapping pip via ensurepip ..." -ForegroundColor Cyan
    & $VenvPy -m ensurepip --upgrade
}

$ReqFile = Join-Path $RepoRoot "requirements.txt"
$HashFile = Join-Path $VenvDir ".requirements.sha256"
$ReqHash = (Get-FileHash -LiteralPath $ReqFile -Algorithm SHA256).Hash
$NeedInstall = $true
if (Test-Path -LiteralPath $HashFile) {
    $OldHash = (Get-Content -LiteralPath $HashFile -Raw).Trim()
    if ($OldHash -eq $ReqHash) { $NeedInstall = $false }
}

if ($NeedInstall) {
    Write-Host "[2/3] Installing dependencies from requirements.txt ..." -ForegroundColor Cyan
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install -r $ReqFile
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed. Check network/proxy and rerun start.bat."
    }
    $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($HashFile, $ReqHash, $Utf8NoBom)
} else {
    Write-Host "[2/3] Dependencies already up to date (requirements.txt hash unchanged)." -ForegroundColor Green
}

Write-Host "[3/3] Starting Streamlit at http://127.0.0.1:8501 ..." -ForegroundColor Green
& $VenvPy -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
