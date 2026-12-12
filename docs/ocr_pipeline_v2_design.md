# SubtitleOCR 核心管线全面重构方案与实施计划

## Goal Description

当前 [pipeline.py](../src/subtitle_ocr/core/pipeline.py) 采用“单帧独立 Det+Rec → 按单帧识别字符串相似度切段 → Stage 2 再跑 Det+Rec 二分精修”的管线，存在四个系统性根因：

1. **时序切段与单帧文字识别强耦合**：任意 1 帧背景干扰造成单字抖动（如 9 字台词 `哪个是减盐的酱油啊` 因 1 字翻为繁体 `減` 相似度 `16/18 = 0.8889 < 0.90`）或双语掉行，都会立刻把同一条连续字幕撕裂为多段，且 Stage 2 非单调尾部二分会漏更新 `end_sec`。
2. **输入侧 HDR 10-bit 对比度折半**：直接对 HDR10 (`smpte2084`) / HLG (`arib-std-b67`) 解码为 `bgr24` 会将白色字幕压灰至 `~140/255`（正常 SDR 约 `235/255`），使检测与识别对背景干扰极度敏感。
3. **未利用硬字幕的物理不变量**：硬字幕在 1~5 秒存续期内像素绝对静止而背景持续运动，逐帧直接把带背景杂乱纹理的原图送入 Rec，浪费了天然的多帧去背景信息。
4. **Apple Silicon GPU 远未吃满**：单路 FFmpeg 解码串行喂料、GPU 线程内同步执行 CPU `DBPostProcess`（含全局 `_db_lock` 串行锁）、静态 Batch 仅 `8`、且对同一条字幕的每帧重复跑 Rec 与 Stage 2 多次 Rec。

本次重构在不改动 GUI 布局的前提下，**完全重写 `src/subtitle_ocr/core/` 识别管线**，严格遵守以下约束：
- **多语种与双语**：支持**中文、英文、横排日文**（汉字 + 平假名 + 片假名）硬字幕，覆盖中英、中日、日英及双色/多行双语。
- **macOS Apple Silicon GPU 优先**：以压满 MacBook Apple GPU 与多路 VideoToolbox 解码器为目标（先不考虑 Windows 加速，保留纯 CPU 回退用于无头测试）。
- **模型锁定**：沿用 RapidOCR 离线 **`PP-OCRv6 medium`** 模型（实测字典共 `18,708` 字符，原生包含 `15,565` 汉字、`86` 平假名、`94` 片假名、`58` 半角片假名及完整拉丁/数字字符；保留 `small` 配置项兼容）。
- **严格过滤背景非台词文字**：升级为**时空四维过滤**（运动漂移 + 常驻水印 + 自适应多带视觉画像 + Rec 后低多样性终审）。

---

### 实测验证基线（Apple M3 Max &《疾风劲草》HDR 实片）

在编写本计划前，已在当前 MacBook（**Apple M3 Max**, 14 核 CPU）上对《疾风劲草 S01E01》（3840×1616, 60fps, H.265 10-bit HDR `smpte2084`）翻车片段 `00:03:45.53 ~ 00:03:47.89` 与 CoreML 吞吐做了实测验证：

#### 1. 视觉笔画跟踪 + HDR PQ LUT + 时序去背景 + 对齐 CTC 融合实测

- **视觉笔画方向梯度相关性（不依赖任何 OCR）**：
  - 字幕出现前 `225.490s`：`cos = +0.0203`, `proj = +0.0018`
  - 字幕出现帧 `225.530s`：**`cos = +0.9872`, `proj = +0.9711`**（50× 阶跃）
  - 字幕存续全程 `225.530s ~ 227.850s`（含原 `227.25 ~ 227.85` 抖动区）：**`cos = +0.9786 ~ +0.9963`**，零掉沟、零拆段
  - 字幕消失帧 `227.890s`：**`cos = -0.0075`, `proj = -0.0007`**（100× 阶跃，精确锁定 `00:03:45,530 --> 00:03:47,890`）
- **最差帧（`227.290s`）上 `PP-OCRv6 medium` 识别效果演进**：

| 输入视图 | 识别文本 | 置信度 | `P(减)` | `P(減)` |
| --- | --- | ---: | ---: | ---: |
| 原始 HDR 帧（未做色调映射） | 哪个是**減**盐的酱油啊 ❌ | `0.9700` | `0.2690` | `0.7309` |
| + 轻量 PQ→SDR LUT（白字 `145→229`） | 哪个是**减**盐的酱油啊 ✅ | `0.9642` | `0.6780` | `0.3220` |
| + 段内多帧时序中值 (`M`) | 哪个是**减**盐的酱油啊 ✅ | `0.9766` | `0.7901` | `0.2099` |
| + 时序软去背景合成 (`I_clean`) | 哪个是**减**盐的酱油啊 ✅ | **`0.9864`** | **`0.8779`** | **`0.1221`** |
| + 5 视图像素对齐 CTC 概率融合 | 哪个是**减**盐的酱油啊 ✅ | `0.9791` | `0.8126` | `0.1874` |

#### 2. Apple M3 Max CoreML MLProgram 吞吐实测

| 阶段 | 分桶尺寸 | `MLComputeUnits` | Batch | 并发 Worker | 实测吞吐 (items/s) | 结论 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Det (`medium`) | `160×960` | `ALL` | `8` | `1` | `182.4` | 旧版基线 |
| Det (`medium`) | `160×960` | `ALL` | `16` | `1` | `183.8` | 稳定 |
| Det (`medium`) | `160×960` | `ALL` | `16` | `2` | **`196.2`** | **最优（隐藏调度气泡，较 `CPUAndGPU` 快 13~16%）** |
| Det (`medium`) | `256×960` | `ALL` | `16` | `1` | **`118.0`** | 显著优于 `CPUAndGPU` (`101.5`) |
| Rec (`medium`) | `48×320` | `ALL` | `8` | `1` | `456.9` | 旧版基线 |
| Rec (`medium`) | `48×320` | `ALL` | `32` | `1` | `502.1` | 吞吐提升 +10% |
| Rec (`medium`) | `48×320` | `ALL` | `32` | `2` | **`547.6`** | **最优（+20%，5000 裁剪行仅需 ~9s）** |

> 关键发现：`MLComputeUnits="ALL"` 在 M3 Max 上全面胜出（同时调动 GPU 与 Neural Engine）；真正的性能瓶颈在于**单路 FFmpeg 4K 解码**与 **GPU 线程内同步跑 CPU `DBPostProcess`**。新架构通过 2~4 分片并行 VideoToolbox + GPU/CPU 三级异步解耦，可将 42 分钟 4K 60fps 视频端到端耗时从 ~10 分钟压缩至 **~1.5 分钟量级**。

---

## User Review Required

> **1. GUI 实时预览行为微调（界面零改动）**
> 新架构中 Stage 1 仅执行全片高速 GPU 检测与视觉特征采集（不再对每帧重复跑 Rec），因此识别过程中：
> - 进度条分三段展示：`阶段1/3：GPU 检测与背景过滤`（0~45%）→ `阶段2/3：视觉切段与时间轴精修`（45~75%）→ `阶段3/3：去背景融合识别`（75~100%）。
> - 右侧表格通过现有 `on_live_entry` 回调在 **Stage 3 批次识别完成时逐批写入最终高精度条目**（不再出现旧版 Stage 1 粗糙草稿行反复闪跳后被整体替换的现象）。
> - `tests/test_pipeline_e2e.py` 中检查旧文案 `"阶段1/2：..."` 的断言将同步更新。

> **2. macOS 优先与 CoreML 编译缓存升级**
> - 本次重构专注 **macOS Apple Silicon**（CoreML `MLProgram` + `MLComputeUnits="ALL"` + 双并发推理 Worker + 多分片 VideoToolbox）；Windows DirectML 不做专项优化，但保留纯 CPU 路径以支持无头单测与 `--self-check`。
> - 新静态 Batch 配置（Det `16/16/8`、Rec `32/32/32/16/16`）会写入独立缓存前缀 `v2_*`（位于 `~/Library/Caches/SubtitleOCR/coreml_cache/`），首次命中新分桶时有 ~10~15 秒一次性编译开销，后续直接加载缓存。

> **3. 竖排日文与 Mock 引擎兼容性**
> - 已按确认要求**专注横排日文**（含平/片假名、长音符、汉字、中日/日英双语及小字振假名自然过滤），不引入竖排旋转分支。
> - 现有单测中仅实现 `.recognize()` 的鸭子类型 Mock 引擎（如 `_LowConfEngine`、`_TailDropoutEngine`）将在 `SubtitleOcrPipeline` 中保留轻量兼容分支，确保既有契约单测与 UI 冒烟测试全部通过。

---

## Proposed Changes

### 整体数据流与阶段划分

```mermaid
flowchart LR
    subgraph S1["Stage 1: 全片高速检测 (0% - 45%)"]
        D1["2~4 路 VideoToolbox 分片解码 + HDR LUT"] --> P1["CPU 预处理池 (4~6 线程)"]
        P1 --> G1["双 Worker 纯 GPU Det (ALL, bs=16)"]
        G1 --> C1["多线程 CPU DBPostProcess + 紧凑特征 (6KB prob_map + 16KB grad)"]
    end

    subgraph S15["Stage 1.5: 全局过滤与视觉切段 (45% - 50%)"]
        C1 --> F1["时空四维过滤 (运动漂移 + 常驻水印 + 多带画像)"]
        F1 --> V1["视觉时序切段 (DBNet IoU + 方向梯度 cos + 双语抗掉行)"]
    end

    subgraph S2["Stage 2: 边界精修与去背景 (50% - 75%)"]
        V1 --> W2["4~6 线程合并窗口拉帧 (边界 ±0.25s + 段内 5~9 关键帧)"]
        W2 --> B2["1D 前缀和全局最优变点精修 (纯视觉模板, 歧义回退 GPU)"]
        W2 --> T2["共识稳定框 + 时序中值/软去背景合成 (I_clean + M + Top3)"]
    end

    subgraph S3["Stage 3: 融合识别与收敛 (75% - 100%)"]
        B2 --> R3["双 Worker 超大 Batch GPU Rec (ALL, bs=32)"]
        T2 --> R3
        R3 --> L3["像素对齐多视图 CTC 概率融合 + 中/英/日解码"]
        L3 --> M3["Rec 后水印多样性终审 + 无损后收敛 -> SubtitleEntry"]
    end
```

---

### Component 1: Core Models & HDR Video Decoding

#### [MODIFY] [models.py](../src/subtitle_ocr/models.py)
- 为 `VideoMeta` 增加向后兼容的默认字段，供 HDR 自动探测使用（不破坏现有构造调用）：
  ```python
  @dataclass(slots=True)
  class VideoMeta:
      path: Path
      width: int
      height: int
      fps: float
      duration_sec: float
      pix_fmt: str = ""
      color_transfer: str = ""
      color_primaries: str = ""
      is_hdr: bool = False
  ```

#### [MODIFY] [ffmpeg.py](../src/subtitle_ocr/core/ffmpeg.py)
- **HDR 元数据探测与轻量 ROI LUT 色调映射**：
  - `_probe_with_ffprobe` 扩展 `-show_entries` 读取 `pix_fmt,color_transfer,color_primaries`；当 `color_transfer in {"smpte2084", "arib-std-b67"}` 时标记 `is_hdr = True`。
  - 新增 `build_hdr_to_sdr_lut(color_transfer: str) -> np.ndarray | None`：
    - `smpte2084` (HDR10 PQ)：ST.2084 EOTF → `ref_white=203 nits` 柔和滚降 `x / (1 + 0.15*x)` → sRGB OETF 预生成 `uint8[256]` 查找表。
    - `arib-std-b67` (HLG)：HLG 逆 OETF → sRGB OETF 预生成 `uint8[256]` 查找表。
  - 新增 `apply_hdr_lut(image_bgr: np.ndarray, lut: np.ndarray | None) -> np.ndarray`（直接 `cv2.LUT`，耗时 < 0.05ms/ROI），确保 Stage 1 / Stage 2 / Stage 3 与单帧提取看到完全一致的像素分布。
- **多分片并行 VideoToolbox 解码（macOS 优化）**：
  - 新增 `stream_roi_frames_sharded(...)`：
    - 当 `span_sec >= 60.0` 且 `sys.platform == "darwin"` 时，按 `num_shards = min(4, max(2, int(span_sec // 60)))` 将 `[safe_start, safe_end]` 对齐到 `1 / sample_fps` 整数步边界切分；短片段自动退化为 `1` 分片。
    - 并发启动多个 VideoToolbox FFmpeg 子进程（各自带异常自动回退软解与 `cancel_event` 联动），通过有界队列输出 `(global_frame_idx, timestamp_sec, role_frames)`，并在主汇总端按 `global_frame_idx` 去重合并，消除分片接缝重复或跳帧。
- **合并窗口批量抽帧增强**：
  - 扩展 `extract_window_frames(...)` 支持 `hdr_lut: np.ndarray | None = None`，并在单次 coalesced chunk 拉帧中同时覆盖 Stage 2 过渡边界帧与段内关键帧（4~6 并发 VideoToolbox 线程）。

---

### Component 2: High-Throughput Decoupled Apple GPU Inference Engine

#### [MODIFY] [coreml_static.py](../src/subtitle_ocr/core/coreml_static.py)
- **按桶自适应静态 Batch + 双并发 CoreML Worker**：
  ```python
  DET_BUCKETS: tuple[tuple[int, int], ...] = ((160, 960), (256, 960), (512, 960))
  DET_BATCH_BY_BUCKET: dict[tuple[int, int], int] = {
      (160, 960): 16,
      (256, 960): 16,
      (512, 960): 8,
  }
  REC_WIDTH_BUCKETS: tuple[int, ...] = (192, 320, 480, 640, 1024)
  REC_BATCH_BY_BUCKET: dict[int, int] = {
      192: 32,
      320: 32,
      480: 32,
      640: 16,
      1024: 16,
  }
  COREML_GPU_WORKERS = 2
  ```
  - 保持实测最优的 `MLComputeUnits = "ALL"`，`cache_tag` 升级为 `v2_{variant}_{stage}_b{bs}_{h}x{w}`。
  - 每个活跃分桶按需懒创建 `num_gpu_workers`（默认 `2`）个独立 `ort.InferenceSession` 实例，消除跨线程锁竞争与命令队列气泡。
- **彻底剥离 GPU 线程内的 CPU 后处理**：
  - 删除全局 `self._db_lock`，改为线程局部 `threading.local()` 持有独立 `DBPostProcess` 实例（多核 CPU 零锁并发执行）。
  - 新增纯 GPU 推理接口：
    - `run_det_tensor(bucket_h, bucket_w, batch_tensor, worker_idx=0) -> np.ndarray`：只执行 `det_sess.run`，直接返回 `(B, 1, H, W)` 概率张量。
    - `postprocess_det_map(pred_single, item, prob_map_size=(32, 192)) -> DetPostResult`：在 CPU 线程池运行，返回 `(raw_boxes, det_boxes, det_prob_map_u8)`，其中 `det_prob_map_u8` 仅占 `6 KB/帧`。
    - `run_rec_probs_batch(crops_bgr: list[np.ndarray]) -> list[RecProbOutput]`：按 `REC_WIDTH_BUCKETS` 分桶，由 `num_gpu_workers` 并行大 Batch 推理，返回 `(probs: np.ndarray[T, V], valid_steps: int, resized_w: int, bucket_w: int)` 供多视图对齐融合。
- **日语友好的 CTC 空格恢复 (`decode_ctc_with_spaces`)**：
  - 扩展 `_CJK_PUNCT_NO_SPACE`：补全日语长音符 `ー`、中点 `・`、波浪 `〜～`、引号 `「」『』`、感叹/省略 `！？…♪` 及全部促音/拗音小假名（`ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ`）。
  - 当相邻两字符均属中日汉字/假名（`is_cjk_or_kana`）时，提高空格插入门槛（要求 `gap_cols >= 6` 且 `max_sp >= 0.04`，或极宽间隔 `>= 8` 且 `max_sp >= 0.015`），既杜绝 `コーヒー` / `減塩` 中间被误插空格，又完整保留双人对话大间距空格。
  - 保留原有 `run()` / `run_batch()` / `run_batch_features()` 兼容方法供试识别与单测调用。

#### [MODIFY] [ocr_engine.py](../src/subtitle_ocr/core/ocr_engine.py)
- 透传新版 V2 引擎接口（`supports_v2_pipeline`, `character_list`, `prepare_det_item`, `run_det_tensor`, `postprocess_det_map`, `run_rec_probs_batch`）。
- 在无 Metal GPU 的 CPU 回退路径上（`RapidOCR` 或 `StaticCoreMLRunner(force_cpu_providers=True)`）同样实现 `detect_frame_raw(image_bgr)` 与 `run_rec_probs_batch(crops_bgr)`，使**离线单测与无头 CI 也能完整覆盖 V2 视觉切段 + 去背景融合 + CTC 概率融合全流程**。

---

### Component 3: Spatio-Temporal 4D Background Text Filter

#### [MODIFY] [box_filter.py](../src/subtitle_ocr/core/box_filter.py)
- **保留所有现有公共 API 与类型签名**，确保 [test_box_filter.py](../tests/test_box_filter.py) 100% 继续通过。
- 新增 **Rec 前检测框特征 `DetBox`**（含几何坐标、`BoxVisualStats`、以及新增的 `outline_score` 描边对比度与轻量 `edge_hash: uint64` 局部笔画哈希）。
- 新增 **时空四维过滤流水线（在 Stage 1 全片 Det 完成后全局执行）**：
  1. **维度 1 — 时间运动漂移过滤 (`filter_moving_scene_boxes`)**：
     - 跨相邻帧关联候选框，检测中心漂移速度（`Δcx` / `Δcy` 连续同向移动）与孤立单帧闪现（前后均无同位静态框且无高置信描边），直接滤除移动招牌、街景字、衣服印花。
  2. **维度 2 — 常驻静态水印/台标过滤 (`detect_static_watermark_zones`)**：
     - 对固定坐标网格统计 `edge_hash` 连续不变时长；凡连续不变 `>= max(20.0s, 0.35 * span_sec)` 且至少跨 `40` 帧的静态区域，直接标为台标/水印掩码（支持剔除位于字幕区角落甚至与字幕同高的常驻 Logo）。
  3. **维度 3 — Rec 前多带自适应视觉画像 (`fit_visual_subtitle_profile`)**：
     - 复用并升级多带聚类与对齐学习逻辑，用**视觉事件多样性**（同带内不同 `edge_hash` 簇数量 ≥ 4）替代原文本多样性，支持最多 4 条垂直带（白+黄双色中英双语、中日/日英双语、1/2 行对称折行、深底浅字/浅底深字、居中/左/右对齐与宽间距双人对话救回）。
     - 支持日语振假名（小字注音）自然过滤：仅保留符合主/副字幕带字高比例（`>= 0.35 * med_bh`）与共现频次的正式台词带，避免零散微小振假名污染主行。
  4. **维度 4 — Rec 后低多样性终审 (`filter_post_rec_watermarks`)**：
     - Stage 3 识别完成后，对同一水平带内偏离主锚点且整片仅输出 1 种固定字符串的孤立角标做二次兜底剔除。
- **中/英/日同行拼接优化 (`join_same_line_segments`)**：
  - 汉字与平/片假名统一按无空格紧凑拼接（仅当 `gap >= 0.25 * avg_h` 时保留对话空格）；ASCII/英文单词间维持标准空格；中/日与英文混排维持自然间距。

---

### Component 4: Visual Temporal Segmentation & 1D Global Optimal Changepoint Refinement

#### [NEW] [visual_tracker.py](../src/subtitle_ocr/core/visual_tracker.py)
- **紧凑帧视觉记录 `VisualFrameRecord`**（仅在有候选框的帧保存梯度缩略图，45 分钟 4K 视频峰值内存仅 ~120~180MB）：
  - `timestamp_sec: float`
  - `det_prob_map: np.ndarray` (`uint8[32, 192]`)
  - `grad_x: np.ndarray | None`, `grad_y: np.ndarray | None` (`int8[48, 384]` 量化 Sobel 梯度，仅在命中字幕带时保存)
  - `band_boxes: dict[int, list[DetBox]]`
- **视觉连续性度量 (`compute_visual_continuity`)**：
  - 在每个活跃字幕带的检测框并集内计算：
    - `stroke_grad_cos`：高梯度笔画像素（`mag >= p85`）上的方向梯度余弦相似度；
    - `det_iou`：下采样 `det_prob_map` 的软 IoU；
    - `span_iou`：检测框几何 IoU。
  - **跨场景硬切 & 背景滑动鲁棒性**：即便背景剧变，只要字形内轮廓方向梯度 `stroke_grad_cos >= 0.72`（或 `>= 0.60` 且 `det_iou >= 0.75`），即判定为同一字幕事件延续。
  - **双语单行短暂遮挡免疫**：当多带字幕中主带视觉保持不变（`stroke_grad_cos >= 0.80` 且 `span_iou >= 0.78`），而副带暂时变空且**未出现不同新笔画**时，判定为同一双语事件的延续而非切段；若副带出现高梯度新文字（`stroke_grad_cos < 0.45`）或主带内容变化，则干净切开。
  - **无缝切换 0 帧空白检测**：相邻两句台词切换时 `stroke_grad_cos` 会骤降至 `0.00 ~ 0.35`，直接标记为 `abut_next=True / abut_prev=True` 的紧邻新事件。
- **事件构建输出 `VisualSubtitleEvent`**：
  - 记录每个事件的粗扫起止帧、紧邻标志、各字幕带内的所有有效 `DetBox` 列表，以及内部采样帧时间戳（供 Stage 2 合并拉帧）。
- **1D 全局最优变点边界精修 (`refine_boundary_changepoint`)**：
  - 从事件内部稳定帧计算参考中值笔画梯度模板 `(ref_gx, ref_gy, stroke_mask)`。
  - 对过渡窗口（`±0.25s`，25fps 约 `10~14` 帧）内的**所有帧**向量化计算相关性曲线 `s_A(i)`、`s_B(i)`（单窗口 < 1ms）：
    - `Blank → Event B`：全局搜索最优切点 $k^*$，最大化 $\sum_{i<k}(\tau - s_B(i)) + \sum_{i\ge k}(s_B(i) - \tau)$；
    - `Event A → Blank`：全局搜索最优切点 $k^*$，最大化 $\sum_{i<k}(s_A(i) - \tau) + \sum_{i\ge k}(\tau - s_A(i))$；
    - `Event A → Event B`：全局搜索最优切点 $k^*$，最大化 $\sum_{i<k}(s_A(i) - s_B(i)) + \sum_{i\ge k}(s_B(i) - s_A(i))$。
  - **彻底消灭非单调二分失效问题**（如原 `227.800` 尾部漏更新）。
  - **低区分度自动兜底**：若左右两半段平均得分差 `|mean_left - mean_right| < 0.15`（例如整句只改 1 个数字 `1 → 2`），自动将该边界加入 `ambiguous_boundaries`，在 Stage 3 用大 Batch GPU Rec 精确裁决。

---

### Component 5: Multi-Frame Temporal Background Cleaning & Aligned CTC Fusion

#### [NEW] [temporal_fusion.py](../src/subtitle_ocr/core/temporal_fusion.py)
- **固定共识裁剪框 (`compute_consensus_line_crops`)**：
  - 按事件内所有有效帧的 `DetBox` 分行聚类（每条字幕带内合并紧密子框、保留宽间距双人对话独立子框），对每行取中位数稳定矩形框 `(x1, y1, x2, y2)` 并加安全留白（左右 `+4px`、上下 `+2px`），彻底消除逐帧框高抖动。
- **时序软去背景合成 (`synthesize_multi_views`)**：
  - 对事件内部 $K$ 帧（均匀采样 `5~11` 帧，避开首尾各 1 帧防淡入淡出污染）按同一共识框裁剪，得到 `(K, h, w, 3)` 栈：
    1. 计算 RGB 时序中值图 `med_crop` 与时间离散度 `spread = max_c(P80 - P20)`；
    2. **静止镜头保护**：若 `P90(spread) < 12.0`（背景本身未移动），直接保留原画质，不做背景替换；
    3. **柔化运动背景抑制**：`alpha = clip((36 - spread) / 22, 0, 1)` → `(5,5)` 椭圆膨胀保留抗锯齿描边光晕 → `(3,3)` 高斯羽化 → 将运动背景平滑混合至与字幕极性相反的纯色中性底（浅字配深灰 `28`，深字配浅灰 `228`），输出平滑 RGB **`clean_crop`**；
    4. **分层时间采样 Top-3 干净单帧**：从事件内部候选帧 `[first=0, best_mid in 1..k-2, last=k-1]` 按首、最优中间与尾帧跨度取 3 帧（兼顾全段最大时间覆盖与清晰度权重排序），组装最多 5 张严格像素对齐的视图及权重：`[(clean_crop, 0.30), (med_crop, 0.25), (top1, 0.18), (top2, 0.15), (top3, 0.12)]`。
- **事件内多视图语义冲突检测与内部精准拆分（Stage 2/3 闭环，避免像素背景误切）**：
  - Stage 1.5 不在像素梯度域强行做局部窗口分割（因为动态人物/衣物轮廓穿过不变文字的局部梯度与极少字无缝替换完全同构，会引发过多误切），而是将极少字无缝切换延后至语义已完全解码的 Stage 2/3 处理：
  - 零额外推理开销下利用 `[0, best_mid, k-1]` 3 张原生单帧解码文本，通过 `detect_raw_view_text_conflict` 检查是否存在单调异文冲突（屏蔽段中瞬时单帧误识与 CJK 异体/标点差异）；一旦命中，`_resolve_intra_event_conflict` 仅针对该事件按原生帧率拉窗执行粗扫确定稳定游程 → `refine_boundary_changepoint` 精准切点定位 → 按子事件重新执行多视图对齐 CTC 概率融合，同时配合 Stage 3 后收敛的高置信度数字差异守卫，彻底解决 `我七十一 / I'm 71.` → `我七十五 / I'm 75.` 及 `第1次...` → `第2次...` 类少字无缝替换吞句问题。
- **像素对齐多视图 CTC 概率融合 (`fuse_aligned_ctc_probs`)**：
  - 因同一行所有视图裁剪尺寸 `(h, w)` 绝对一致，经 `PP-OCRv6_rec_medium` 输出的概率矩阵 `(T, V)` 与 `valid_steps` 逐列严格对齐。
  - 直接计算加权平均概率矩阵 `P_fused = Σ w_v · probs_v` 后送入 `decode_ctc_with_spaces` 解码。
  - **防误抹安全校验**：若 `clean_crop` 单独解码的字符数比 `med_crop + top_frames` 短超过 25%（极端微动文字情况），自动剔除 `clean_crop` 仅用 `med_crop + top_frames` 重新加权融合。

---

### Component 6: Multi-Language Post-Convergence & Unified Pipeline Orchestrator

#### [MODIFY] [text_merger.py](../src/subtitle_ocr/core/text_merger.py)
- 保留原有公开函数供旧单测与 Mock 引擎回退使用。
- 新增 **CJK 简繁/异体等价折叠表 (`fold_cjk_variants_for_compare`)**（覆盖常见简繁/日文新字体形近异体对如 `减↔減`、`别↔別`、`么↔麼`、`国↔國`、`学↔學`、`体↔體`、`气↔氣` 等），**仅在相似度比较时使用，绝不改写最终输出字符**（保证简中/繁中/日文汉字原样保留）。
- 新增 **`consolidate_final_entries(entries, similarity_threshold, max_gap_sec=0.35)`**：
  - 在 `min_duration_sec` 与 `min_confidence` 过滤**之后**运行，彻底修复“中间短误识段被删后，前后同文本字幕未被合并”的结构漏洞；对视觉层极端保守切分的紧邻同文本或双语掉行残片做无损合并。
  - 含高置信度数字差异守卫：对于置信度均 `>= 0.96`、时长均 `>= 0.5s`、非截断关系且阿拉伯/中文数字序列不同的相邻条目（如 `第1次...` 与 `第2次...`、`我七十一` 与 `我七十五`），禁止误合并。

#### [MODIFY] [pipeline.py](../src/subtitle_ocr/core/pipeline.py)
- 保持 `SubtitleOcrPipeline.run(video_path, rois, settings, cancel_event, on_progress, on_live_entry) -> list[SubtitleEntry]` 签名与 `OcrSettings` 字段 100% 不变。
- 主执行路径 `_run_v2_pipeline` 完整串联：
  1. **Stage 1（0% → 45%）**：`stream_roi_frames_sharded` + HDR LUT + 3 级异步 GPU Det 池（Prep 线程池 → 双 Worker 纯 GPU Det → 多线程 CPU `DBPostProcess`）→ 收集 `VisualFrameRecord`。
  2. **Stage 1.5（45% → 50%）**：若 `settings.filter_background_text=True` 则运行 4D 过滤 + `fit_visual_subtitle_profile`；随后运行 `segment_visual_events` 生成 `VisualSubtitleEvent` 列表。
  3. **Stage 2（50% → 75%）**：合并所有事件的边界过渡窗与段内关键帧为 coalesced chunks，由 4~6 线程并发 FFmpeg VideoToolbox 一次拉取（带内存上限控制 ~400MB）；若 `settings.enable_boundary_refine=True` 则执行 1D 全局最优变点精修，并同步生成每行字幕的多视图对齐裁剪栈。
  4. **Stage 3（75% → 100%）**：将全部多视图裁剪（及极少数歧义边界核验帧）按宽桶打包，交给双 Worker 超大 Batch GPU Rec（`bs=32`），执行 `fuse_aligned_ctc_probs`、Rec 后水印多样性终审、`min_confidence` / `min_duration_sec` 过滤与 `consolidate_final_entries` 收敛，并按批触发 `on_live_entry` 推入 GUI 表格。
- 当注入不含 V2 接口的测试 Mock 引擎（如仅实现 `.recognize()`）时，自动走轻量兼容路径，确保旧单测无缝通过。

---

### Swarm 并行实施计划

为避免多 Agent 修改同一文件发生冲突，按清晰的文件所有权分为 **2 个开发波次 + 全程独立校验**：

| 波次 | Worker 名称 | Workspace | 独占文件范围 | 核心交付 |
| --- | --- | --- | --- | --- |
| **Wave 1** | `decoder` | `share` | `models.py`, `core/ffmpeg.py`, `tests/test_ffmpeg.py` | HDR 探测与 PQ/HLG LUT、多分片并行 VideoToolbox 解码、窗口拉帧 LUT 一致性 |
| **Wave 1** | `gpu-engine` | `share` | `core/coreml_static.py`, `core/ocr_engine.py`, `tests/test_coreml_static.py`, `tests/test_ocr_engine.py` | 去除 `_db_lock` 与 GPU 线程 CPU 阻塞、自适应大 Batch、双 Worker 并发、暴露 `det_prob_map` & `rec_probs`、日语 CTC 空格修复 |
| **Wave 1** | `bg-filter` | `share` | `core/box_filter.py`, `tests/test_box_filter.py` | `DetBox` 特征、运动漂移过滤、常驻水印检测、Rec 前视觉多带画像、Rec 后低多样性终审、中/英/日拼接 |
| **Wave 1** | `fusion-merger` | `share` | `core/temporal_fusion.py` [NEW], `core/text_merger.py`, `tests/test_temporal_fusion.py` [NEW], `tests/test_text_merger.py` | 共识稳定框、时序中值与软去背景合成、多视图对齐 CTC 概率融合、CJK 异体等价比较与过滤后二次收敛 |
| **Wave 2** | `tracker-pipeline` | `share` | `core/visual_tracker.py` [NEW], `core/pipeline.py`, `tests/test_visual_tracker.py` [NEW], `tests/test_pipeline_e2e.py` | 视觉时序切段（抗背景移动/硬切/双语掉行）、1D 全局最优变点精修、新 3 阶段全异步 `SubtitleOcrPipeline` 集成 |
| **全程** | `verifier` | `inherit` | 只读审查与验收（不写业务代码） | 审核各 Worker diff 与接口对齐、跑全量 `pytest` + `--self-check` +《疾风劲草》实片验收 + 性能/GPU/内存对比 |

---

## Verification Plan

### Automated Tests
1. **全量单元测试与新增专项测试**（中/英/日单语与双语、背景干扰、HDR、时序融合、视觉切段）：
   ```bash
   QT_QPA_PLATFORM=offscreen uv run pytest -v
   ```
   新增覆盖用例：
   - `tests/test_ffmpeg.py`：HDR PQ/HLG LUT 亮度拉伸、多分片并行解码帧数与时间戳严格一致（无接缝重复/漏帧）。
   - `tests/test_coreml_static.py` & `tests/test_ocr_engine.py`：日语平假名/片假名/长音符（如 `コーヒーを飲みます`、`減塩しょうゆ`、`こんにちは 世界`）无误插空格、多视图原始概率输出形状与解码一致性、双 Worker 并发线程安全。
   - `tests/test_box_filter.py`：运动漂移招牌剔除、常驻静态角标/水印剔除、Rec 前多带视觉画像（含中日/中英/日英双语、白+黄双色）、振假名小字抑制。
   - `tests/test_visual_tracker.py`：背景移动/镜头硬切不拆段、双语单行亮背景遮挡不拆段、0 帧无缝台词切换精准切段、1D 全局最优变点在非单调尾部噪声下精确收敛。
   - `tests/test_temporal_fusion.py`：移动干扰背景擦除、完全静止镜头安全退化、像素对齐多视图 CTC 概率融合翻转 50/50 误识字。
   - `tests/test_pipeline_e2e.py`：端到端合成测试（中英双语 + 运动背景 + 背景招牌/水印 + 亮背景遮挡双语行 + 日文横排字幕 + 中日双语字幕）。
2. **离线自检与 GUI 冒烟验证**：
   ```bash
   uv run subtitle-ocr --self-check
   QT_QPA_PLATFORM=offscreen uv run pytest tests/test_ui_smoke.py -v
   ```

### Real-Video & Performance Verification
1. **《疾风劲草 S01E01》实片回归验收**（`00:00:00 ~ 00:04:30`）：
   - 验收指标 1：原 #64/#65 完整合并为单条 **`00:03:45,530 --> 00:03:47,890` `哪个是减盐的酱油啊`**（无拆段、无 `減` 误识、无 `227.800` 早截断）。
   - 验收指标 2：前 4.5 分钟所有正常字幕（#1~#81）召回率与时间戳精度不低于旧版，且无新增背景杂字误检。
   - 验收指标 3：对比重构前后端到端耗时、Apple GPU 占用率与峰值 RSS 内存（目标：4.5 分钟 4K 60fps 耗时从 `63s` 降至 `< 20s`，峰值内存 `< 1.0 GB`）。
2. **双语 / 日文实片抽检 & GUI 人工核验**：
   - 在 GUI 中直接加载视频点击「开始识别」，确认进度条三阶段显示流畅、表格结果正常更新、双击改字/删除/导出 UTF-8 SRT 正常。
   - 如有需要，执行 `bash scripts/build_macos.sh --no-dmg` 验证 macOS `.app` 离线打包自检通过。
