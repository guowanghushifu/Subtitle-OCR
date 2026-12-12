# Reserved Windows build script for SubtitleOCR (run on Windows x64)
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

if (-not (Test-Path "assets/models/ppocrv6_small/manifest.json") -or -not (Test-Path "assets/models/ppocrv6_medium/manifest.json")) {
    Write-Host "[INFO] Downloading PP-OCRv6 small & medium models..."
    uv run python scripts/download_models.py
}

Write-Host "[INFO] Syncing dependencies (with onnxruntime-directml)..."
uv sync

Write-Host "[INFO] Building SubtitleOCR Windows portable directory..."
uv run pyinstaller --noconfirm packaging/subtitle_ocr.spec

$AppDir = Join-Path $RootDir "dist/SubtitleOCR"
$ExePath = Join-Path $AppDir "SubtitleOCR.exe"
$ZipPath = Join-Path $RootDir "dist/SubtitleOCR-Windows-x64.zip"

if (-not (Test-Path $ExePath)) {
    throw "Expected executable not found: $ExePath"
}

Write-Host "[INFO] Running frozen bundle self-check..."
& $ExePath --self-check

if (Test-Path $ZipPath) {
    Remove-Item $ZipPath -Force
}

Write-Host "[INFO] Creating portable archive: $ZipPath"
Compress-Archive -Path $AppDir -DestinationPath $ZipPath -CompressionLevel Optimal
Write-Host "[OK] Built Windows artifact: $ZipPath"
