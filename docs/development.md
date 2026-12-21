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

## Windows 打包（x64 独立 EXE）

在 Windows x64 上使用 PowerShell 7（或 Windows PowerShell）运行构建脚本：

```powershell
pwsh -File scripts/build_windows.ps1
```

默认构建单文件独立可执行程序 `dist/SubtitleOCR-v<version>-Windows-x64.exe` 与对应的 `.sha256` 校验文件，并自动执行 `--self-check` 验证离线模型、DirectML GPU（无 GPU 时自动验证 CPU 回退）与 FFmpeg 探测。

如需输出传统的目录版压缩包（用于排查打包依赖），可使用：

```powershell
pwsh -File scripts/build_windows.ps1 -Mode onedir
```

## 自动发布

推送 `v*` 标签会触发 [GitHub Actions 发布工作流](../.github/workflows/release.yml)，并行在 macOS arm64 与 Windows x64 上下载 PP-OCRv6 small/medium 模型、构建并自检应用，随后统一将 macOS `.dmg`、Windows 独立 `.exe` 及对应的 `.sha256` 校验文件上传至 GitHub Release。

若仅 Windows 构建失败，工作流仍会发布通过校验的 macOS 安装包。可对同一标签重新运行完整工作流，向已有 Release 补充 Windows 安装包。
