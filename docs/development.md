# 源码运行与打包

## 本地运行

安装 [uv](https://docs.astral.sh/uv/) 和 FFmpeg，确保能在终端运行 `ffmpeg` 和 `ffprobe`。在仓库根目录执行以下命令。

```bash
uv sync
uv run python scripts/download_models.py
uv run subtitle-ocr
```

uv 会按需安装 Python 3.12。下载脚本会将 PP-OCRv6 的 small 和 medium 模型保存到 `assets/models/` 并校验文件。

## 自检与测试

自检会检查离线模型加载、合成图片识别和 FFmpeg。第二条命令运行完整测试套件。

```bash
uv run subtitle-ocr --self-check
QT_QPA_PLATFORM=offscreen uv run pytest -v
```

## macOS 打包（Apple 芯片）

```bash
bash scripts/build_macos.sh
./dist/SubtitleOCR.app/Contents/MacOS/SubtitleOCR --self-check
```

构建产物为 `dist/SubtitleOCR.app` 和 `dist/SubtitleOCR-v<version>-macOS-arm64.dmg`。第二条命令用于自检打包后的应用。

## Windows 打包（x64）

在 Windows x64 上用 PowerShell 运行预留的构建脚本。

```powershell
./scripts/build_windows.ps1
```

## 自动发布

推送 `v*` 标签会触发 [GitHub Actions 发布工作流](../.github/workflows/release.yml)，自动下载两种模型、构建并自检 macOS 应用，随后将 DMG 和 SHA-256 校验文件上传至 GitHub Release。
