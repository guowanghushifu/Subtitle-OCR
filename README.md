# SubtitleOCR

面向中文、英文与日文（横排）硬字幕及双语字幕的视频桌面提取工具，基于 **PySide6 (Qt6)**、**RapidOCR (`PP-OCRv6 small / medium`)** 与 **FFmpeg**。

## 界面截图

### SDR 1080p 双语字幕识别结果

![SDR 1080p双语字幕识别结果](docs/screenshots/sdr_1080p_bilingual.png)

### HDR 2160p 简体中文识别结果

![HDR 2160p简体中文识别结果](docs/screenshots/hdr_2160p_zh_cn.png)

## 核心特性

- **内置双规格离线 OCR 模型（`small` / `medium` 可切换）**：安装包同时内置 RapidOCR **PP-OCRv6 medium**（精度更高，默认）与 **PP-OCRv6 small**（速度更快）统一中英混排模型，可在顶部工具栏或「设置」中随时切换，完全离线使用。
- **置信度阈值严格过滤**：可在顶部工具栏与「设置」中配置置信度阈值（`0.00–1.00`，默认 `0.95`），识别置信度低于该阈值的文字块与字幕条目将被直接丢弃，不进入结果列表和导出文件。
- **GPU 硬件加速与智能降载**：
  - macOS：采用**静态尺寸分桶 + CoreML `MLProgram` 双 Worker 并发**将 PP-OCRv6 Det/Rec 算子卸载到 Apple GPU 执行；FFmpeg 多分片并发抽帧（支持 HDR10 PQ/HLG 自动色彩映射与 VideoToolbox 硬件解码）；仅当关闭 GPU 或回退 CPU 路径时受设置中的 CPU 线程数限制。
  - Windows（预留）：通过 `onnxruntime-directml` 支持 **DirectML**（兼容 NVIDIA / AMD / Intel 显卡）。
- **交互式音视频预览与双角色框选**：
  - 完整音视频播放器（播放/暂停、进度条拖动、音量控制、±5 秒快进退、±1 帧逐帧步进）。
  - 支持在预览画面上通过鼠标直接画框、拖拽移动、八方向缩放及坐标数值微调。
  - 预设两种角色：**主字幕框**（蓝色，必选）与 **顶部注释框**（琥珀色，可选），坐标按画面相对比例（`0.0–1.0`）存储，可跨分辨率复用。
  - 支持**试识别当前帧**，正式扫描前可快速验证框选位置与识别效果。
- **V2 三阶段视觉跟踪识别管线**：
  1. **阶段 1 — GPU 检测与四维时空背景过滤**：多分片并行解码 + 异步 GPU 检测，通过时间运动漂移过滤、常驻静态水印检测、Rec 前多带自适应视觉画像（支持双语双色、HDR10 暗白台词、日文振假名抑制）与 1D 紧凑笔画视觉切段生成稳定字幕事件，过滤场景杂字。
  2. **阶段 2 — 原帧率 1D 变点校准与时序去背景合成**：对出现/消失/切换过渡窗口采用 1D 全局最优变点收敛起止时间，同时为每行字幕生成去背景合成图、时序中值图与首/中/尾分层清晰单帧。
  3. **阶段 3 — 批量多视图 CTC 融合与语义收敛**：大 Batch GPU 识别并做时间轴微抖对齐与多视图 CTC 概率融合，对极少字无缝替换自动触发事件内精确回溯拆分，结合识别后低多样性终审、数字差异守卫与 CJK 异体等价合并输出高质量字幕。
- **轻量校对与导出**：
  - 识别结果列表支持低置信度高亮提示、点击条目自动跳帧核对、双击改字及删除误识别条目。
  - 合并主字幕与顶部注释并按时间顺序导出标准 **UTF-8 SRT**（无 BOM）。
- **批量队列**：支持拖入多个视频排队识别，共用框选比例或为单个视频指定独立框选区域，完成后自动在原视频旁生成同名 `.srt` 文件。

## FFmpeg 外部依赖说明

安装包**不内置** FFmpeg，运行时按以下优先级自动查找：

1. 「设置」中用户手动指定的 FFmpeg 路径；
2. 应用程序同目录（macOS 下包含 `SubtitleOCR.app` 所在文件夹；Windows 下为 `SubtitleOCR.exe` 同目录）；
3. 系统 `PATH` 环境变量（macOS 下同时自动检查 `/opt/homebrew/bin`、`/usr/local/bin`、`/opt/local/bin`）。

若未找到 FFmpeg，启动或打开视频时会弹出引导提示。macOS 可通过 Homebrew 安装：

```bash
brew install ffmpeg
```

## 开发与本地运行

前置依赖：`uv`（自动拉取 Python 3.12）、本机 `ffmpeg`（及 `ffprobe`）。

```bash
# 1. 安装依赖（Python 3.12 + PySide6 + RapidOCR >= 3.10）
uv sync

# 2. 下载并校验离线 PP-OCRv6 small 与 medium 模型到 assets/models/
uv run python scripts/download_models.py

# 3. 启动桌面端 GUI
uv run subtitle-ocr

# 4. 运行自检（离线模型加载 + 合成图 OCR + FFmpeg 检测）
uv run subtitle-ocr --self-check
```

### 运行测试套件

```bash
QT_QPA_PLATFORM=offscreen uv run pytest -v
```

## 打包发布

### macOS（Apple Silicon `.app` / `.dmg`）

```bash
bash scripts/build_macos.sh
```

构建完成后产出：
- `dist/SubtitleOCR.app`
- `dist/SubtitleOCR-v<version>-macOS-arm64.dmg`（例如 `dist/SubtitleOCR-v0.1.4-macOS-arm64.dmg`）

可通过以下命令验证打包产物在完全离线环境下的模型加载与推理状态：

```bash
./dist/SubtitleOCR.app/Contents/MacOS/SubtitleOCR --self-check
```

### Windows（x64 便携目录 `.zip`，已预留构建脚本与 CI）

在 Windows x64 环境执行：

```powershell
./scripts/build_windows.ps1
```

同时仓库已配置 GitHub Actions 自动发布工作流 [`.github/workflows/release.yml`](.github/workflows/release.yml)，推送 `v*` 标签后会自动下载 PP-OCRv6 `small` / `medium` 双模型、构建并自检 `SubtitleOCR-v<version>-macOS-arm64.dmg`（附 `.sha256` 校验文件），然后自动创建 GitHub Release 并上传 DMG 资产。
