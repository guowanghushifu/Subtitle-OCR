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

### 发布说明

工作流从当前标签沿第一父提交查找上一个版本标签，汇总两个版本之间的非合并提交。请用中文描述用户能感知的变化，例如 `fix(ocr): 减少片尾职员表对字幕定位的干扰`。脚本保留标题原文，不做翻译。

- `feat`、`fix`、`perf`、`refactor` 分别归入新增功能、问题修复、性能优化、功能优化。
- 忽略 `docs`、`test`、`ci` 和 `chore(release)`，其余提交归入其他变更。完整变更链接保留全部提交。
- 重新发布时，工作流只更新 `<!-- subtitle-ocr:notes:start -->` 和 `<!-- subtitle-ocr:notes:end -->` 之间的内容。请把手写补充放在标记外。已有正文没有标记时，仅更新附件。

在仓库根目录可用已有标签预览发布说明。传入的文件名用于模拟本次可下载的安装包。

```bash
python3 scripts/release_notes.py v0.3.0-beta.5 --repo guowanghushifu/Subtitle-OCR \
  --assets SubtitleOCR-v0.3.0-beta.5-macOS-arm64.dmg SubtitleOCR-v0.3.0-beta.5-Windows-x64.exe
```
