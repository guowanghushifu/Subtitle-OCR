# SubtitleOCR

面向中文、英文与日文（横排）硬字幕及双语字幕的视频桌面提取工具，基于 **PySide6 (Qt6)**、**RapidOCR (`PP-OCRv6 small / medium`)** 与 **FFmpeg**。

## 使用方法

1. **打开视频**：将视频文件拖入窗口，或点击顶部工具栏 **「打开视频」** 选择目标视频。
2. **检测主字幕**：点击播放器下方的 **「自动检测主字幕」** 按钮自动定位字幕区域（也可直接在画面上手动拖拽/缩放蓝色主字幕框，或按需启用顶部注释框并通过「试识别当前帧」预览效果）。
3. **启动 OCR**：按需在顶部工具栏选择模型规格（默认 `PP-OCRv6 medium`）与置信度阈值，点击 **「开始识别」** 启动三阶段识别；完成后可在右侧列表点击跳帧校对、双击修改并导出标准 `.srt` 字幕。

## V4.3 视频字幕识别

单片和批量任务统一使用 [V4.3](docs/ocr_pipeline_v4_3_design.md)。新配置默认使用 **PP-OCRv6 medium、5 fps、90% 置信度阈值**，最短字幕时长为 0.10 秒。已有配置沿用保存的设置，阈值可在顶部工具栏调整。

- **自动检测主字幕** 会抽查不同时段的画面，排除密集名单。未找到稳定的硬字幕时，单片模式保留原框，批量自动定位会将该项标为失败并继续下一项。若只有局部对白，可以手动框选。播放器中可关闭的软字幕可用 FFmpeg 等工具直接提取。
- **5 fps** 在相邻检测点之间检查笔画变化，发现短暂文字或判断有争议时，局部补做 10 fps 检测。
- **10 fps** 完整检测公共点和中间点，保留低采样率下的候选。源帧率足够时，对争议区域再补到 20 fps。
- **校对与导出** 单片识别完成后，点击「待核对」可跳帧查看低于阈值或归属存疑的候选。手动勾选加入的条目会参与导出，其中低于本次识别阈值的条目显示橙色底色。达标字幕正常显示，字符、标点和空格的识别分歧仅保留在诊断记录中。批量任务只自动导出通过筛选的条目。

## 界面截图

### SDR 1080p 双语字幕识别结果

![SDR 1080p双语字幕识别结果](docs/screenshots/sdr_1080p_bilingual.png)

### HDR 2160p 简体中文识别结果

![HDR 2160p简体中文识别结果](docs/screenshots/hdr_2160p_zh_cn.png)

## 核心特性

- **内置双规格离线 OCR 模型（`small` / `medium` 可切换）**：安装包同时内置 RapidOCR **PP-OCRv6 medium**（精度更高，默认）与 **PP-OCRv6 small**（速度更快）统一中英混排模型，可在顶部工具栏或「设置」中随时切换，完全离线使用。
- **置信度阈值严格过滤**：可在顶部工具栏与「设置」中配置置信度阈值（`0–100%`，默认 `90%`），最终置信度低于该阈值的条目默认不进入结果列表和导出文件。
- **GPU 硬件加速与智能降载**：
  - macOS：采用**静态尺寸分桶 + CoreML `MLProgram` 双 Worker 并发**将 PP-OCRv6 Det/Rec 算子卸载到 Apple GPU 执行；FFmpeg 多分片并发抽帧（支持 HDR10 PQ/HLG 自动色彩映射与 VideoToolbox 硬件解码）；仅当关闭 GPU 或回退 CPU 路径时受设置中的 CPU 线程数限制。
  - Windows（预留）：通过 `onnxruntime-directml` 支持 **DirectML**（兼容 NVIDIA / AMD / Intel 显卡）。
- **交互式音视频预览与双角色框选**：
  - 完整音视频播放器（播放/暂停、进度条拖动、音量控制、±5 秒快进退、±1 帧逐帧步进）。
  - 支持在预览画面上通过鼠标直接画框、拖拽移动、八方向缩放及坐标数值微调。
  - 预设两种角色：**主字幕框**（蓝色，必选）与 **顶部注释框**（琥珀色，可选），坐标按画面相对比例（`0.0–1.0`）存储，可跨分辨率复用。
  - 支持**试识别当前帧**，正式扫描前可快速验证框选位置与识别效果。
- **V4.3 三阶段识别流程**
  1. 在自动或手动选定的区域内初读，按片学习版式，为每行保留独立的对齐位置，并检查局部文字是否伴随滚动列表。根据笔画变化、初读冲突和换句把握补采，重算整段的空白和换句。
  2. 在事件内部及边界附近重新取图，用稳定笔画定位切点，生成去背景图、中值图和清晰单帧。局部采样最高 25 fps。对切镜和疑似漏框的区间，检查前景笔画是否连续。
  3. 批量识别和对齐多幅图像的字符概率。按行核对初读与复读，对疑似混入背景的行，比较原图和稳定描边限定的前景图。保留相邻近似句的独立时间段。
  - 进度条按 60%、28%、12% 估算三个阶段的工作量。第二阶段计数包括字幕图像提取和边界处理任务，第三阶段显示待融合识别的图像处理进度。批量任务需要自动定位时，每个视频的前 10% 用于定位，剩余进度按上述比例分配。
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
