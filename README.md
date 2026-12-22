# SubtitleOCR

SubtitleOCR 可以离线识别直接嵌在视频画面里的硬字幕，支持中文、英文、横排日文和双语字幕，导出 UTF-8 编码的 SRT 文件。

如果视频已有文本字幕轨，可以直接提取，无需 OCR。

## 安装

### Apple 芯片 Mac
1. 从 [GitHub Releases](https://github.com/guowanghushifu/Subtitle-OCR/releases) 下载并打开 `.dmg` 文件，将 SubtitleOCR 拖入「应用程序」。
2. 安装包已包含识别模型。请另行安装 FFmpeg，使用 Homebrew 可运行 `brew install ffmpeg`。如果应用仍提示找不到 FFmpeg，请在「设置」中选择 `ffmpeg` 可执行文件。

### Windows 10 / 11 (x64)
1. 从 [GitHub Releases](https://github.com/guowanghushifu/Subtitle-OCR/releases) 下载独立可执行文件 `SubtitleOCR-v<version>-Windows-x64.exe`，双击即可运行（已内置识别模型，无需安装）。
2. 自动支持 **GPU 加速**（支持 Intel / AMD 集成显卡与 NVIDIA / AMD / Intel 独立显卡，包含 FFmpeg `D3D11VA` 硬件解码与 RapidOCR `DirectML` 批量推理），双显卡设备默认优先使用独立显卡，也可在「设置」中手动切换指定显卡；无硬件 GPU 时自动回退 CPU。
3. 请另行安装 FFmpeg，可在终端运行 `winget install Gyan.FFmpeg`，或将 `ffmpeg.exe` 与 `ffprobe.exe` 放到 `SubtitleOCR.exe` 同一目录下，或在「设置」中手动选择。

## 提取字幕

1. 将视频拖入窗口，或点击「打开视频」。
2. 点击「自动检测主字幕」，或用「框选主字幕」手动画框。找一帧台词较长的画面，确认蓝框覆盖整行和两端的标点，双语字幕要框住两行。点击「试识别当前帧」检查效果。
3. 点击「开始识别」。如果只想提取一段，请先设置「识别时段」。
4. 在右侧列表中单击字幕跳转到对应画面，双击修改文字。若有漏句，打开「待核对」，勾选需要保留的条目，点击「加入选中字幕」。
5. 点击「导出 SRT」保存字幕。重新识别会替换当前结果，请先导出已校对的内容。

## 常用设置

- **短台词密集**时，可在「设置」中将「字幕扫描帧率」从默认的 5 fps 调到 10 fps，识别耗时会增加。
- **想加快识别**时，可在顶部工具栏将默认的 `medium` 模型切换为 `small`。
- **置信度阈值**默认为 90%。低于阈值的字幕默认不导出，单个视频可在「待核对」中找回。
- **画面顶部也有注释**时，点击「框选顶部注释」单独框选，导出时会与主字幕按时间合并。
- **检查更新**时，正式版只提示更新的正式版。Beta 版同时检查正式版和 Beta 版，提示其中版本号最高的更新。

## 批量处理

点击「批量添加」选择多个视频，再点击「开始批量识别」。每个视频优先使用单独指定或已保存的字幕框，否则自动检测。字幕位置一致的剧集可勾选「所有视频共用当前字幕框比例」。

字幕会自动保存在各自的视频目录中。遇到同名 SRT 文件时，应用会另取文件名，保留原文件。

<details>
<summary>查看界面截图</summary>

![1080p 双语字幕识别结果](docs/screenshots/sdr_1080p_bilingual.png)

![4K HDR 简体中文字幕识别结果](docs/screenshots/hdr_2160p_zh_cn.png)

</details>

[源码运行与打包](docs/development.md)
