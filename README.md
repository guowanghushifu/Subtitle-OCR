# SubtitleOCR

面向中文、英文与日文（横排）硬字幕及双语字幕的视频桌面提取工具，基于 **PySide6 (Qt6)**、**RapidOCR (`PP-OCRv6 small / medium`)** 与 **FFmpeg**。

## 使用方法

1. **打开视频**：将视频文件拖入窗口，或点击顶部工具栏 **「打开视频」** 选择目标视频。
2. **检测主字幕**：点击播放器下方的 **「自动检测主字幕」** 按钮自动定位字幕区域（也可直接在画面上手动拖拽/缩放蓝色主字幕框，或按需启用顶部注释框并通过「试识别当前帧」预览效果）。
3. **启动 OCR**：按需在顶部工具栏选择模型规格（默认 `PP-OCRv6 medium`）与置信度阈值，点击 **「开始识别」** 启动三阶段识别；完成后可在右侧列表点击跳帧校对、双击修改并导出标准 `.srt` 字幕。

## 试用 V4

在项目根目录运行下列命令，当前进程的单片和批量任务会使用 V4。仍可逐片自动定位或拖动字幕框，手动框是搜索边界。模型和采样设置沿用界面配置。

```sh
SUBTITLE_OCR_PIPELINE=v4 .venv/bin/python -m subtitle_ocr
```

常规启动保留 V3。V4 用共同的 5 fps 观测学习片内版式，再根据新帧和原图复读修订时间轴。10 fps 会完整检测额外采样点。[设计方案](docs/ocr_pipeline_v4_design.md) 和 [验证记录](docs/ocr_v4_validation.md) 说明当前实现范围、测试方法和发布条件。

## v3 视频字幕识别

默认使用 **PP-OCRv6 medium，首轮 5 fps**。5 fps 会在相邻检测点之间检查笔画变化，发现短暂文字或判断有争议时，补做 10 fps 检测。10 fps 首轮检测全部公共点和中间点，源帧率足够时对争议区域再补到 20 fps。新配置的最短字幕时长为 0.10 秒。已有配置保留用户设置，时长过滤在时间轴精修后生效。

[设计、实片标注与复现方法](docs/ocr_pipeline_v3_design.md) 说明了适用范围、主要取舍和测试结果。[蓝军审查记录](docs/ocr_v3_adversarial_review.md) 说明逐片定位、宽框对照和旧流程的处理范围。首版 v3 在 Mac 上用 CoreML Apple GPU 处理《什么意思夫妇》前 10 分钟，本次 5 fps 耗时 39.72 秒，10 fps 耗时 66.73 秒。两档共用同一个进程，5 fps 先运行。时长统计覆盖完整 10 分钟，准确率仅评估人工标注区间。

## v2 历史性能参考

测试环境：MacBook Pro（Apple M3 Max · 14 核 CPU · 36 GB 内存 · macOS），使用默认 `PP-OCRv6 medium` + CoreML Apple GPU 加速及默认参数（`sample_fps=5`、开启时间轴边界精修）。以下均为 **10 分钟** 视频片段的**单任务冷启动**端到端总耗时（包含阶段 1–3 全流程；批量连续识别复用 CoreML 缓存时，后续视频可再缩短约 4–5 秒）：

| 测试视频（前 10 分钟） | 分辨率与编码 | 帧率 / 动态范围 | 识别条数 | 端到端耗时 | 处理速度 |
| --- | --- | --- | ---: | ---: | ---: |
| 什么意思夫妇 | 1920×1032 · H.264 | 24 fps · SDR | 194 条 | **35.7 s** | **16.8× 实时** |
| Young Sheldon S03E01 | 1920×1080 · H.265 10bit | 23.98 fps · SDR | 221 条 | **39.1 s** | **15.3× 实时** |
| 火场追凶 S01E01 | 3840×1632 · H.265 10bit | 25 fps · HDR10 | 188 条 | **46.0 s** | **13.1× 实时** |
| 欢迎来龙餐馆 | 3840×2080 · H.265 10bit | 24 fps · HDR10 / DV | 123 条 | **53.4 s** | **11.2× 实时** |
| 疾风劲草 S01E01 | 3840×1616 · H.265 10bit | 60 fps · HDR10 | 181 条 | **69.5 s**（热缓存 65.4 s） | **8.6× 实时** |

## 界面截图

### SDR 1080p 双语字幕识别结果

![SDR 1080p双语字幕识别结果](docs/screenshots/sdr_1080p_bilingual.png)

### HDR 2160p 简体中文识别结果

![HDR 2160p简体中文识别结果](docs/screenshots/hdr_2160p_zh_cn.png)

## 核心特性

- **内置双规格离线 OCR 模型（`small` / `medium` 可切换）**：安装包同时内置 RapidOCR **PP-OCRv6 medium**（精度更高，默认）与 **PP-OCRv6 small**（速度更快）统一中英混排模型，可在顶部工具栏或「设置」中随时切换，完全离线使用。
- **置信度阈值严格过滤**：可在顶部工具栏与「设置」中配置置信度阈值（`0–100%`，默认 `95%`），最终置信度低于该阈值的条目会被过滤，不进入结果列表和导出文件。
- **GPU 硬件加速与智能降载**：
  - macOS：采用**静态尺寸分桶 + CoreML `MLProgram` 双 Worker 并发**将 PP-OCRv6 Det/Rec 算子卸载到 Apple GPU 执行；FFmpeg 多分片并发抽帧（支持 HDR10 PQ/HLG 自动色彩映射与 VideoToolbox 硬件解码）；仅当关闭 GPU 或回退 CPU 路径时受设置中的 CPU 线程数限制。
  - Windows（预留）：通过 `onnxruntime-directml` 支持 **DirectML**（兼容 NVIDIA / AMD / Intel 显卡）。
- **交互式音视频预览与双角色框选**：
  - 完整音视频播放器（播放/暂停、进度条拖动、音量控制、±5 秒快进退、±1 帧逐帧步进）。
  - 支持在预览画面上通过鼠标直接画框、拖拽移动、八方向缩放及坐标数值微调。
  - 预设两种角色：**主字幕框**（蓝色，必选）与 **顶部注释框**（琥珀色，可选），坐标按画面相对比例（`0.0–1.0`）存储，可跨分辨率复用。
  - 支持**试识别当前帧**，正式扫描前可快速验证框选位置与识别效果。
- **v3 三阶段识别流程**
  1. 在自动或手动选定的区域内初读，按片学习版式。根据笔画变化、初读冲突和换句把握补采，重算整段的空白和换句。
  2. 在事件内部及边界附近重新取图，用稳定笔画定位切点，生成去背景图、中值图和清晰单帧。局部采样最高 25 fps。
  3. 批量识别和对齐多幅图像的字符概率。按行核对初读与复读，有分歧时用原始帧改变识别尺度复核。保留相邻近似句的独立时间段。
- **轻量校对与导出**：
  - 识别结果列表支持低置信度高亮提示、点击条目自动跳帧核对、双击改字及删除误识别条目。
  - 单片任务取消或失败时保留当前校对稿。成功后整批替换，重新识别前请先导出需要保留的改动。
  - 合并主字幕与顶部注释并按时间顺序导出标准 **UTF-8 SRT**（无 BOM）。
- **批量队列**
  - 默认逐片选框，依次使用队列中的独立框、该片保存的框、自动检测的主字幕框。定位失败会提示指定独立框，后续影片继续处理。同版式剧集可勾选“所有视频共用当前字幕框比例”。
  - 批量输出到视频所在目录。已有同名字幕时依次使用 `片名.ocr.srt`、`片名.ocr.2.srt` 等可用文件名，队列显示实际路径。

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
- `dist/SubtitleOCR-v<version>-macOS-arm64.dmg`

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
