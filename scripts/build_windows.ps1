# Build standalone Windows x64 executable (or optional portable onedir zip) for SubtitleOCR
[CmdletBinding()]
param(
    [ValidateSet("onefile", "onedir")]
    [string]$Mode = "onefile",
    [switch]$SkipSync,
    [switch]$SkipSelfCheck,
    [switch]$PreferHF
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    $LocalUv = Join-Path $env:USERPROFILE ".local\bin"
    if (Test-Path (Join-Path $LocalUv "uv.exe")) {
        $env:PATH = "$LocalUv;$env:PATH"
    }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required to build SubtitleOCR. Install it from https://docs.astral.sh/uv/"
}

if (-not $SkipSync) {
    Write-Host "[INFO] Syncing dependencies (with onnxruntime-directml)..."
    uv sync --frozen
    if ($LASTEXITCODE -ne 0) {
        throw "uv sync --frozen failed with exit code $LASTEXITCODE"
    }
}

if (-not (Test-Path "assets/models/ppocrv6_small/manifest.json") -or -not (Test-Path "assets/models/ppocrv6_medium/manifest.json")) {
    Write-Host "[INFO] Bundled models missing, downloading PP-OCRv6 small & medium..."
    $dlArgs = @("run", "python", "scripts/download_models.py", "--variants", "small", "medium")
    if ($PreferHF) {
        $dlArgs += "--prefer-hf"
    }
    & uv @dlArgs
    if ($LASTEXITCODE -ne 0) {
        throw "download_models.py failed with exit code $LASTEXITCODE"
    }
}

$AppVersion = ""
if ($env:APP_VERSION) {
    $AppVersion = $env:APP_VERSION.Trim().TrimStart("v", "V")
}
if (-not $AppVersion) {
    $AppVersion = (uv run --offline python -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])").Trim()
    if ($LASTEXITCODE -ne 0 -or -not $AppVersion) {
        throw "Failed to resolve APP_VERSION from pyproject.toml"
    }
}

$env:APP_VERSION = $AppVersion
$env:WINDOWS_BUNDLE_MODE = $Mode
if (-not $env:PYINSTALLER_CONFIG_DIR) {
    $env:PYINSTALLER_CONFIG_DIR = Join-Path $RootDir "build\.pyinstaller"
}

$ArtifactStem = "SubtitleOCR-v$AppVersion-Windows-x64"
$DistDir = Join-Path $RootDir "dist"

if ($Mode -eq "onefile") {
    $env:WINDOWS_EXE_NAME = $ArtifactStem
    $TargetExe = Join-Path $DistDir "$ArtifactStem.exe"
    Write-Host "[INFO] Building SubtitleOCR v$AppVersion standalone Windows x64 EXE with PyInstaller..."
    uv run --offline pyinstaller --noconfirm packaging/subtitle_ocr.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }

    if (-not (Test-Path $TargetExe)) {
        throw "Expected standalone executable not found: $TargetExe"
    }

    if (-not $SkipSelfCheck) {
        Write-Host "[INFO] Running frozen standalone executable self-check..."
        $LogFile = Join-Path $RootDir "build\self_check_windows.log"
        if (Test-Path $LogFile) {
            Remove-Item $LogFile -Force
        }
        $proc = Start-Process -FilePath $TargetExe -ArgumentList @("--self-check", "--self-check-log", "`"$LogFile`"") -Wait -PassThru -NoNewWindow
        if (Test-Path $LogFile) {
            Get-Content $LogFile -Encoding UTF8 | ForEach-Object { Write-Host $_ }
        }
        if ($proc.ExitCode -ne 0) {
            throw "Frozen executable self-check failed with exit code $($proc.ExitCode)"
        }
        if (-not (Test-Path $LogFile) -or -not (Select-String -Path $LogFile -Pattern "\[PASS\]" -Quiet)) {
            throw "Frozen executable self-check did not report [PASS]"
        }
    }

    $ShaFile = "$TargetExe.sha256"
    $Hash = (Get-FileHash -Path $TargetExe -Algorithm SHA256).Hash.ToLowerInvariant()
    $Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
    [System.IO.File]::WriteAllText($ShaFile, "$Hash  $(Split-Path -Leaf $TargetExe)`n", $Utf8NoBom)

    $SizeMB = [Math]::Round((Get-Item $TargetExe).Length / 1MB, 1)
    Write-Host "[OK] Built Windows standalone executable ($SizeMB MB):"
    Write-Host "  - $TargetExe"
    Write-Host "  - $ShaFile"
}
else {
    Write-Host "[INFO] Building SubtitleOCR v$AppVersion Windows portable directory (onedir)..."
    uv run --offline pyinstaller --noconfirm packaging/subtitle_ocr.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }

    $AppDir = Join-Path $DistDir "SubtitleOCR"
    $ExePath = Join-Path $AppDir "SubtitleOCR.exe"
    $ZipPath = Join-Path $DistDir "$ArtifactStem.zip"

    if (-not (Test-Path $ExePath)) {
        throw "Expected executable not found: $ExePath"
    }

    if (-not $SkipSelfCheck) {
        Write-Host "[INFO] Running frozen portable bundle self-check..."
        $LogFile = Join-Path $RootDir "build\self_check_windows.log"
        if (Test-Path $LogFile) {
            Remove-Item $LogFile -Force
        }
        $proc = Start-Process -FilePath $ExePath -ArgumentList @("--self-check", "--self-check-log", "`"$LogFile`"") -Wait -PassThru -NoNewWindow
        if (Test-Path $LogFile) {
            Get-Content $LogFile -Encoding UTF8 | ForEach-Object { Write-Host $_ }
        }
        if ($proc.ExitCode -ne 0) {
            throw "Frozen bundle self-check failed with exit code $($proc.ExitCode)"
        }
    }

    if (Test-Path $ZipPath) {
        Remove-Item $ZipPath -Force
    }

    Write-Host "[INFO] Creating portable archive: $ZipPath"
    Compress-Archive -Path $AppDir -DestinationPath $ZipPath -CompressionLevel Optimal
    $ShaFile = "$ZipPath.sha256"
    $Hash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
    [System.IO.File]::WriteAllText($ShaFile, "$Hash  $(Split-Path -Leaf $ZipPath)`n", $Utf8NoBom)
    Write-Host "[OK] Built Windows portable archive:"
    Write-Host "  - $ZipPath"
    Write-Host "  - $ShaFile"
}
