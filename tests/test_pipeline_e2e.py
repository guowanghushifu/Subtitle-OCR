"""End-to-end 3-stage V4.3 pipeline tests on generated videos (CN/EN/JP, dual-ROI, filtering)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.core import event_windows, readout, scan
from subtitle_ocr.core.event_windows import (
    _merge_switch_line_boxes,
    _select_nearest_frame_index,
)
from subtitle_ocr.core.ffmpeg import find_ffmpeg
from subtitle_ocr.core.ocr_engine import OcrEngine
from subtitle_ocr.core.pipeline import SubtitleOcrPipeline
from subtitle_ocr.core.scan import _format_stage1_progress_msg
from subtitle_ocr.core.srt import entries_to_srt, write_srt
from subtitle_ocr.core.temporal_fusion import ConsensusLineBox
from subtitle_ocr.core.text_merger import text_similarity
from subtitle_ocr.models import NormalizedRect, OcrSettings, RoiRole

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_sample_video import (  # noqa: E402
    GROUND_TRUTH_MAIN,
    GROUND_TRUTH_TOP,
    find_cjk_font,
    generate_sample_video,
)


def test_full_pipeline_bilingual_and_top_note(tmp_path: Path) -> None:
    ff = find_ffmpeg()
    assert ff is not None

    mp4_path = tmp_path / "bilingual_e2e.mp4"
    generate_sample_video(mp4_path, ffmpeg_bin=str(ff))

    engine = OcrEngine(use_gpu=True)
    pipeline = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=ff)

    rois = {
        RoiRole.MAIN: NormalizedRect(0.10, 0.77, 0.80, 0.20),
        RoiRole.TOP_NOTE: NormalizedRect(0.15, 0.03, 0.70, 0.13),
    }
    settings = OcrSettings(sample_fps=3.0, min_confidence=0.60, enable_boundary_refine=True)

    progress_updates: list[tuple[float, str]] = []
    entries = pipeline.run(
        video_path=mp4_path,
        rois=rois,
        settings=settings,
        on_progress=lambda pct, msg: progress_updates.append((pct, msg)),
    )

    assert progress_updates and progress_updates[-1][0] == 1.0
    progress_msgs = [msg for _, msg in progress_updates]
    assert [p for p, _ in progress_updates] == sorted(p for p, _ in progress_updates)
    assert [next(p for p, m in progress_updates if m.startswith(f"阶段 {i}/3："))
            for i in (1, 2, 3)] == [0.0, 0.60, 0.88]
    assert progress_msgs[0] == "正在读取视频信息…"
    assert "阶段 1/3：分析字幕样式与换句位置" in progress_msgs
    assert not any("复查疑难片段" in m for m in progress_msgs)
    assert any("提取字幕图像并精修起止时间（" in m for m in progress_msgs)
    assert any("多帧融合识别字幕文字（" in m for m in progress_msgs)
    assert progress_msgs[-3:] == [
        "阶段 3/3：校正分句与起止时间",
        "阶段 3/3：筛选并生成字幕结果",
        f"识别完成（{len(entries)} 条字幕）",
    ]

    main_entries = [e for e in entries if e.role == RoiRole.MAIN]
    top_entries = [e for e in entries if e.role == RoiRole.TOP_NOTE]

    assert len(main_entries) == len(GROUND_TRUTH_MAIN), f"Unexpected MAIN cues: {main_entries}"
    assert len(top_entries) == len(GROUND_TRUTH_TOP), f"Unexpected TOP_NOTE cues: {top_entries}"

    for got, (exp_s, exp_e, exp_txt) in zip(main_entries, GROUND_TRUTH_MAIN):
        sim = text_similarity(got.text, exp_txt)
        assert sim >= 0.85, f"Text mismatch: {got.text!r} vs {exp_txt!r} (sim={sim:.2f})"
        assert abs(got.start_sec - exp_s) <= 0.10, f"Start drift: {got.start_sec} vs {exp_s}"
        assert abs(got.end_sec - exp_e) <= 0.10, f"End drift: {got.end_sec} vs {exp_e}"

    for got, (exp_s, exp_e, exp_txt) in zip(top_entries, GROUND_TRUTH_TOP):
        sim = text_similarity(got.text, exp_txt)
        assert sim >= 0.85, f"Top note mismatch: {got.text!r} vs {exp_txt!r}"
        assert abs(got.start_sec - exp_s) <= 0.10, f"Top start drift: {got.start_sec} vs {exp_s}"
        assert abs(got.end_sec - exp_e) <= 0.10, f"Top end drift: {got.end_sec} vs {exp_e}"

    srt_path = tmp_path / "bilingual_e2e.srt"
    write_srt(entries, srt_path)
    srt_text = srt_path.read_text(encoding="utf-8")
    assert srt_text == entries_to_srt(entries)
    assert "你好世界" in srt_text
    assert "顶部注释" in srt_text


def test_pipeline_discards_results_below_confidence_threshold(tmp_path: Path, monkeypatch) -> None:
    """Exercise real Det, initial recognition, fusion and the production confidence gate."""
    import subtitle_ocr.core.readout as module

    ff = find_ffmpeg()
    assert ff is not None
    path = tmp_path / "low_conf.mp4"
    generate_sample_video(path, ffmpeg_bin=str(ff))
    pipe = SubtitleOcrPipeline(OcrEngine(use_gpu=False, model_variant="small"), ff)
    results = []
    real = module.transcript

    def low_confidence(*args):
        text, _ = real(*args)
        results.append(text)
        return text, 0.55

    monkeypatch.setattr(module, "transcript", low_confidence)
    live_seen = []
    messages = []
    entries = pipe.run(
        path,
        {RoiRole.MAIN: NormalizedRect(0.1, 0.77, 0.8, 0.2)},
        OcrSettings(end_sec=2.5, min_confidence=0.70, enable_boundary_refine=False),
        on_progress=lambda _, message: messages.append(message),
        on_live_entry=live_seen.append,
    )
    assert any(results)
    assert entries == []
    assert live_seen == []
    assert any("提取字幕图像" in m for m in messages)
    assert not any("精修" in m or "校正分句" in m for m in messages)
    assert pipe.pending_review
    assert messages[-2:] == [
        "阶段 3/3：筛选并生成字幕结果",
        f"未提取到符合条件的字幕，另有 {len(pipe.pending_review)} 条待核对",
    ]


def test_empty_scan_finishes_without_image_or_fusion_stages(monkeypatch, tmp_path):
    from subtitle_ocr.core import pipeline
    from subtitle_ocr.models import VideoMeta

    video = tmp_path / "blank.mp4"
    meta = VideoMeta(video, 1280, 720, 25, 10)
    monkeypatch.setattr(pipeline, "probe_video", lambda *_: meta)
    monkeypatch.setattr(pipeline.adaptive, "scan_video", lambda *_: {})
    updates = []
    pipe = SubtitleOcrPipeline(None, Path("ffmpeg"))
    assert pipe.run(
        video, {RoiRole.MAIN: NormalizedRect(.1, .8, .8, .1)}, OcrSettings(),
        on_progress=lambda p, m: updates.append((p, m)),
    ) == []
    assert updates[-1] == (1.0, "识别结束，所选区域内未发现字幕")
    assert not any(m.startswith(("阶段 2", "阶段 3")) for _, m in updates)


def test_short_two_char_subtitle_in_wide_roi() -> None:
    """A short inscription must still generate measurable edges across a wide ROI."""
    from subtitle_ocr.core.measurements import extract_box_visual_stats
    from subtitle_ocr.core.observations import measure

    font = find_cjk_font(38)
    short = Image.new("RGB", (1024, 160), color=(22, 26, 34))
    ImageDraw.Draw(short).text(
        (470, 56), "好的", font=font, fill="white", stroke_width=2, stroke_fill="black"
    )
    image = np.asarray(short)[:, :, ::-1].copy()
    box = np.array([[460, 50], [560, 50], [560, 115], [460, 115]])
    visual = extract_box_visual_stats(image, 460, 50, 560, 115)
    crops = []

    def collect(crop):
        crops.append(crop)
        return True

    sample = measure(0, 0, image, [box], [visual], collect)
    assert len(crops) == 1
    assert len(sample.readings[0].edges) > 12


def test_stage2_coalesced_batched_boundary_refinement_accuracy(tmp_path: Path) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    cues = [
        (0.50, 1.40, "你好 世界"),
        (1.60, 1.95, "好的"),
        (2.40, 3.80, "今天天气真好 我们去公园吧"),
    ]
    font_path = next(
        (
            p
            for p in (
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "C:/Windows/Fonts/msyh.ttc",
                "C:/Windows/Fonts/simhei.ttf",
            )
            if Path(p).exists()
        ),
        None,
    )
    font = ImageFont.truetype(font_path, 42) if font_path is not None else ImageFont.load_default()

    mp4_path = tmp_path / "dense_short_cues.mp4"
    width, height, fps, total_sec = 1280, 720, 25, 4.5
    cmd = [
        str(ff),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    total_frames = int(total_sec * fps)
    for fi in range(total_frames):
        t = fi / float(fps)
        img = Image.new("RGB", (width, height), color=(18, 22, 28))
        draw = ImageDraw.Draw(img)
        for cs, ce, ctxt in cues:
            if cs <= t < ce:
                bbox = draw.textbbox((0, 0), ctxt, font=font)
                tw = bbox[2] - bbox[0]
                draw.text(
                    ((width - tw) // 2, 595),
                    ctxt,
                    font=font,
                    fill=(255, 255, 255),
                    stroke_width=2,
                    stroke_fill=(0, 0, 0),
                )
                break
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    engine = OcrEngine(use_gpu=True, model_variant="small")
    pipeline = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=ff)
    entries = pipeline.run(
        video_path=mp4_path,
        rois={RoiRole.MAIN: NormalizedRect(0.10, 0.77, 0.80, 0.20)},
        settings=OcrSettings(min_confidence=0.60),
    )

    assert len(entries) == len(cues), f"Expected all short & spaced cues, got: {entries}"
    assert entries[0].text == "你好 世界"
    assert entries[1].text == "好的"
    assert entries[2].text == "今天天气真好 我们去公园吧"
    for got, (exp_s, exp_e, _) in zip(entries, cues):
        assert abs(got.start_sec - exp_s) <= 0.08, f"Start drift: {got.start_sec} vs {exp_s}"
        assert abs(got.end_sec - exp_e) <= 0.08, f"End drift: {got.end_sec} vs {exp_e}"


def test_pipeline_filters_high_confidence_background_sign_text(tmp_path: Path) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    font_path = next(
        (
            p
            for p in (
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "C:/Windows/Fonts/msyh.ttc",
                "C:/Windows/Fonts/simhei.ttf",
            )
            if Path(p).exists()
        ),
        None,
    )
    main_font = ImageFont.truetype(font_path, 40) if font_path is not None else ImageFont.load_default()
    sign_font = ImageFont.truetype(font_path, 22) if font_path is not None else ImageFont.load_default()

    cues = [
        (0.40, 1.40, "今天天气不错"),
        (1.60, 2.50, "我们一起去散步"),
        (2.70, 3.60, "前面有家咖啡店"),
        (3.80, 4.70, "顺便买两杯美式"),
        (4.90, 5.70, "一会儿再继续聊"),
    ]

    mp4_path = tmp_path / "bg_sign_filter.mp4"
    width, height, fps, total_sec = 1280, 720, 25, 6.2
    cmd = [
        str(ff),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(int(total_sec * fps)):
        t = fi / float(fps)
        img = Image.new("RGB", (width, height), color=(28, 34, 44))
        draw = ImageDraw.Draw(img)
        # Persistent off-center background shop sign & corner badge inside the ROI
        if 0.40 <= t < 3.00:
            draw.rectangle((148, 560, 290, 594), fill=(52, 58, 68))
            draw.text((156, 566), "EXIT 2026", font=sign_font, fill=(140, 145, 152))
        if 3.20 <= t < 5.70:
            draw.text((990, 570), "STORE 88", font=sign_font, fill=(135, 140, 148))

        for cs, ce, ctxt in cues:
            if cs <= t < ce:
                bb = draw.textbbox((0, 0), ctxt, font=main_font)
                tw = bb[2] - bb[0]
                draw.text(
                    ((width - tw) // 2, 608),
                    ctxt,
                    font=main_font,
                    fill=(255, 255, 255),
                    stroke_width=2,
                    stroke_fill=(0, 0, 0),
                )
                break
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    engine = OcrEngine(use_gpu=True, model_variant="small")
    pipeline = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=ff)
    roi = {RoiRole.MAIN: NormalizedRect(0.10, 0.76, 0.80, 0.20)}

    filtered_entries = pipeline.run(
        video_path=mp4_path,
        rois=roi,
        settings=OcrSettings(sample_fps=5.0, min_confidence=0.60, filter_background_text=True),
    )
    assert len(filtered_entries) == len(cues), f"Got filtered entries: {filtered_entries}"
    for got, (_, _, exp_txt) in zip(filtered_entries, cues):
        assert "EXIT" not in got.text
        assert "STORE" not in got.text
        assert text_similarity(got.text, exp_txt) >= 0.85

    # Float precision check on exact boundary duration (100.8 - 100.2 == 0.5999999999999943 < 0.6)
    assert (100.8 - 100.2) < 0.6
    from types import SimpleNamespace

    from subtitle_ocr.core.timeline import render
    result = render(
        {RoiRole.MAIN:[SimpleNamespace(start_sec=100.2, end_sec=100.8)]},
        {(RoiRole.MAIN,0): ("你敢",1.,[])}, OcrSettings(min_duration_sec=.6), 101.,
    )
    assert [e.text for e in result] == ["你敢"]


def test_pipeline_bilingual_white_cn_yellow_en_filters_background_signs(tmp_path: Path) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    font_path = next(
        (
            p
            for p in (
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "C:/Windows/Fonts/msyh.ttc",
                "C:/Windows/Fonts/simhei.ttf",
            )
            if Path(p).exists()
        ),
        None,
    )
    cn_font = ImageFont.truetype(font_path, 36) if font_path is not None else ImageFont.load_default()
    en_font = ImageFont.truetype(font_path, 26) if font_path is not None else ImageFont.load_default()
    sign_font = ImageFont.truetype(font_path, 22) if font_path is not None else ImageFont.load_default()

    cues = [
        (0.40, 1.40, "今天天气不错", "Nice weather today"),
        (1.60, 2.50, "我们一起去散步", "Let us take a walk"),
        (2.70, 3.60, "前面有家咖啡店", "Coffee shop ahead"),
        (3.80, 4.70, "顺便买两杯美式", "Get two iced coffees"),
        (4.90, 5.80, "一会儿再继续聊", "Talk again in a bit"),
    ]

    mp4_path = tmp_path / "bilingual_white_cn_yellow_en.mp4"
    width, height, fps, total_sec = 1280, 720, 25, 6.4
    cmd = [
        str(ff),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    yy, xx = np.mgrid[0:height, 0:width]
    for fi in range(int(total_sec * fps)):
        t = fi / float(fps)
        # Bright moving background bands across the subtitle ROI
        stripe = (((xx + fi * 11) // 36) % 2) == 0
        arr = np.where(
            stripe[..., None],
            np.array([150, 160, 175], dtype=np.uint8),
            np.array([32, 42, 56], dtype=np.uint8),
        )
        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)

        if 0.40 <= t < 3.40:
            draw.rectangle((144, 554, 286, 588), fill=(52, 58, 68))
            draw.text((152, 560), "EXIT 2026", font=sign_font, fill=(140, 145, 152))
        if 3.60 <= t < 6.20:
            draw.text((985, 560), "STORE 88", font=sign_font, fill=(135, 140, 148))

        for cs, ce, cn_txt, en_txt in cues:
            if cs <= t < ce:
                cn_bb = draw.textbbox((0, 0), cn_txt, font=cn_font, stroke_width=2)
                cn_w = cn_bb[2] - cn_bb[0]
                draw.text(
                    ((width - cn_w) // 2, 580),
                    cn_txt,
                    font=cn_font,
                    fill=(255, 255, 255),
                    stroke_width=2,
                    stroke_fill=(0, 0, 0),
                )
                en_bb = draw.textbbox((0, 0), en_txt, font=en_font, stroke_width=2)
                en_w = en_bb[2] - en_bb[0]
                draw.text(
                    ((width - en_w) // 2, 636),
                    en_txt,
                    font=en_font,
                    fill=(235, 170, 15),
                    stroke_width=2,
                    stroke_fill=(0, 0, 0),
                )
                break
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    engine = OcrEngine(use_gpu=True, model_variant="small")
    pipeline = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=ff)
    roi = {RoiRole.MAIN: NormalizedRect(0.10, 0.76, 0.80, 0.21)}

    entries = pipeline.run(
        video_path=mp4_path,
        rois=roi,
        settings=OcrSettings(sample_fps=5.0, min_confidence=0.60, filter_background_text=True),
    )
    assert len(entries) == len(cues), f"Got entries: {entries}"
    for got, (_, _, exp_cn, exp_en) in zip(entries, cues):
        assert "EXIT" not in got.text
        assert "STORE" not in got.text
        lines = got.text.splitlines()
        assert len(lines) == 2, f"Expected 2 lines (CN + yellow EN), got: {got.text!r}"
        assert text_similarity(lines[0], exp_cn) >= 0.85
        assert text_similarity(lines[1], exp_en) >= 0.85


def test_pipeline_bilingual_tail_dropout_merged_and_stage2_preserves_full_end(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Remove a row at the observation boundary only, leaving source pixels intact."""
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None
    mp4_path = tmp_path / "bilingual_tail_dropout.mp4"
    font = find_cjk_font(40)
    blank = Image.new("RGB", (1280, 720), (20, 20, 20))
    cue = blank.copy()
    draw = ImageDraw.Draw(cue)
    for y, text in [(582, "不是这个词"), (637, "That's not the line.")]:
        draw.text(
            (640, y),
            text,
            font=font,
            anchor="mt",
            fill="white",
            stroke_width=2,
            stroke_fill="black",
        )
    proc = subprocess.Popen(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-r",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin
    with proc.stdin:
        for i in range(60):
            proc.stdin.write((cue if 10 <= i < 40 else blank).tobytes())
    assert proc.wait() == 0

    pipe = SubtitleOcrPipeline(OcrEngine(use_gpu=False), ff)
    detect = scan.detect_samples
    dropped = []

    def partial(*args, **kwargs):
        records = detect(*args, **kwargs)
        for sample in records[RoiRole.MAIN]:
            if 1.2 <= sample.timestamp_sec < 1.6:
                assert len(sample.readings) == 2
                dropped.append(sample.timestamp_sec)
                sample.readings = [min(sample.readings, key=lambda r: r.box.cy)]
        return records

    monkeypatch.setattr(scan, "detect_samples", partial)
    live = []
    entries = pipe.run(
        mp4_path,
        {RoiRole.MAIN: NormalizedRect(0.1, 0.76, 0.8, 0.21)},
        OcrSettings(min_confidence=0.95, min_duration_sec=0.20),
        on_live_entry=live.append,
    )
    # Both the original observations and the requested midpoint checks lose the row.
    np.testing.assert_allclose(sorted(dropped), [1.2, 1.3, 1.4, 1.5])
    assert live == entries
    assert len(entries) == 1
    assert entries[0].text == "不是这个词\nThat's not the line."
    assert abs(entries[0].start_sec - 0.40) <= 0.08
    assert abs(entries[0].end_sec - 1.60) <= 0.08


def test_pipeline_moving_bg_low_contrast_variant_jitter_stays_merged(tmp_path: Path) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    font_path = next(
        (
            p
            for p in (
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "C:/Windows/Fonts/msyh.ttc",
                "C:/Windows/Fonts/simhei.ttf",
            )
            if Path(p).exists()
        ),
        None,
    )
    font = ImageFont.truetype(font_path, 40) if font_path is not None else ImageFont.load_default()

    mp4_path = tmp_path / "moving_bg_variant_merge.mp4"
    width, height, fps, total_sec = 1280, 720, 25, 4.0
    cmd = [
        str(ff),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    yy, xx = np.mgrid[0:height, 0:width]
    cue_text = "哪个是减盐的酱油啊"
    for fi in range(int(round(total_sec * fps))):
        t = fi / float(fps)
        # High-contrast panning background behind HDR-like compressed white text (165/255)
        stripe = (((xx + fi * 13) // 28) % 2) == 0
        arr = np.where(
            stripe[..., None],
            np.array([155, 165, 175], dtype=np.uint8),
            np.array([28, 34, 42], dtype=np.uint8),
        )
        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)
        if 0.80 <= t < 3.20:
            bb = draw.textbbox((0, 0), cue_text, font=font, stroke_width=2)
            tw = bb[2] - bb[0]
            draw.text(
                ((width - tw) // 2, 604),
                cue_text,
                font=font,
                fill=(185, 185, 185),
                stroke_width=2,
                stroke_fill=(15, 15, 15),
            )
            # Brief partial bright glare wash near tail (3.00s) must not prematurely truncate or split
            if 2.98 <= t < 3.06:
                draw.rectangle((560, 598, 605, 650), fill=(210, 210, 210))
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    engine = OcrEngine(use_gpu=True, model_variant="medium")
    pipeline = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=ff)
    entries = pipeline.run(
        video_path=mp4_path,
        rois={RoiRole.MAIN: NormalizedRect(0.10, 0.77, 0.80, 0.20)},
        settings=OcrSettings(sample_fps=5.0, min_confidence=0.60, filter_background_text=True),
    )

    assert len(entries) == 1, f"Expected 1 merged cue, got: {entries}"
    assert entries[0].text == cue_text
    assert abs(entries[0].start_sec - 0.80) <= 0.10
    assert abs(entries[0].end_sec - 3.20) <= 0.10


def test_pipeline_japanese_horizontal_and_cn_jp_bilingual_e2e(tmp_path: Path) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    jp_font_path = next(
        (
            p
            for p in (
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
                "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "C:/Windows/Fonts/msyh.ttc",
                "C:/Windows/Fonts/YuGothM.ttc",
            )
            if Path(p).exists()
        ),
        None,
    )
    font = (
        ImageFont.truetype(jp_font_path, 38)
        if jp_font_path is not None
        else ImageFont.load_default()
    )

    cues = [
        (0.40, 1.60, ["コーヒーを飲みます"]),
        (1.90, 3.10, ["こんにちは 世界"]),
        (3.40, 4.80, ["日本語の字幕", "中文字幕测试"]),
    ]

    mp4_path = tmp_path / "japanese_and_cn_jp_e2e.mp4"
    width, height, fps, total_sec = 1280, 720, 25, 5.2
    cmd = [
        str(ff),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(int(round(total_sec * fps))):
        t = fi / float(fps)
        img = Image.new("RGB", (width, height), color=(22, 26, 34))
        draw = ImageDraw.Draw(img)
        for cs, ce, lines in cues:
            if cs <= t < ce:
                y = 574 if len(lines) == 2 else 606
                for ln in lines:
                    bb = draw.textbbox((0, 0), ln, font=font, stroke_width=2)
                    tw = bb[2] - bb[0]
                    draw.text(
                        ((width - tw) // 2, y),
                        ln,
                        font=font,
                        fill=(255, 255, 255),
                        stroke_width=2,
                        stroke_fill=(0, 0, 0),
                    )
                    y += 52
                break
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    engine = OcrEngine(use_gpu=True, model_variant="medium")
    pipeline = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=ff)
    entries = pipeline.run(
        video_path=mp4_path,
        rois={RoiRole.MAIN: NormalizedRect(0.10, 0.76, 0.80, 0.21)},
        settings=OcrSettings(sample_fps=5.0, min_confidence=0.60, filter_background_text=True),
    )

    assert len(entries) == len(cues), f"Expected 3 JP/CN+JP cues, got: {entries}"
    assert entries[0].text == "コーヒーを飲みます"
    assert entries[1].text == "こんにちは 世界"
    got_bi_lines = entries[2].text.splitlines()
    assert len(got_bi_lines) == 2, f"Expected 2 lines for CN+JP bilingual cue, got: {entries[2].text!r}"
    assert text_similarity(got_bi_lines[0], "日本語の字幕") >= 0.85
    assert text_similarity(got_bi_lines[1], "中文字幕测试") >= 0.85
    for got, (exp_s, exp_e, _) in zip(entries, cues):
        assert abs(got.start_sec - exp_s) <= 0.10, f"Start drift: {got.start_sec} vs {exp_s}"
        assert abs(got.end_sec - exp_e) <= 0.10, f"End drift: {got.end_sec} vs {exp_e}"


def test_merge_switch_line_boxes_keeps_separate_single_line_boxes() -> None:
    # 2-line bilingual -> 1-line switch must NOT merge into one tall multi-line box
    left_2 = [
        ConsensusLineBox(band_idx=0, line_order=0, x1=200, y1=10, x2=800, y2=50, polarity="light"),
        ConsensusLineBox(band_idx=1, line_order=1, x1=220, y1=65, x2=780, y2=100, polarity="light"),
    ]
    right_1 = [
        ConsensusLineBox(band_idx=0, line_order=0, x1=240, y1=12, x2=760, y2=52, polarity="light"),
    ]
    merged = _merge_switch_line_boxes(left_2, right_1)
    assert len(merged) == 2
    assert merged[0].x1 == 200 and merged[0].x2 == 800 and merged[0].y1 == 10 and merged[0].y2 == 52
    assert merged[1].y1 == 65 and merged[1].y2 == 100
    assert [b.line_order for b in merged] == [0, 1]

    # 1-line top -> 1-line bottom (disjoint vertical rows) must stay 2 separate single-line boxes
    top_1 = [ConsensusLineBox(band_idx=0, line_order=0, x1=200, y1=10, x2=800, y2=48)]
    bot_1 = [ConsensusLineBox(band_idx=0, line_order=0, x1=200, y1=70, x2=800, y2=108)]
    disjoint = _merge_switch_line_boxes(top_1, bot_1)
    assert len(disjoint) == 2
    assert disjoint[0].y2 == 48 and disjoint[1].y1 == 70


def test_pipeline_cpu_fallback_e2e(tmp_path: Path) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    font_path = next(
        (
            p
            for p in (
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "C:/Windows/Fonts/msyh.ttc",
                "C:/Windows/Fonts/simhei.ttf",
            )
            if Path(p).exists()
        ),
        None,
    )
    font = ImageFont.truetype(font_path, 40) if font_path is not None else ImageFont.load_default()
    mp4_path = tmp_path / "cpu_e2e.mp4"
    width, height, fps, total_sec = 1280, 720, 25, 2.0
    cmd = [
        str(ff),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    txt = "你好世界"
    for fi in range(int(round(total_sec * fps))):
        t = fi / float(fps)
        img = Image.new("RGB", (width, height), color=(20, 24, 30))
        if 0.40 <= t < 1.60:
            draw = ImageDraw.Draw(img)
            bb = draw.textbbox((0, 0), txt, font=font, stroke_width=2)
            tw = bb[2] - bb[0]
            draw.text(
                ((width - tw) // 2, 600),
                txt,
                font=font,
                fill=(255, 255, 255),
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    engine = OcrEngine(use_gpu=False, model_variant="small", cpu_threads=2)
    assert engine._static_coreml is None
    pipeline = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=ff)
    entries = pipeline.run(
        video_path=mp4_path,
        rois={RoiRole.MAIN: NormalizedRect(0.10, 0.76, 0.80, 0.21)},
        settings=OcrSettings(sample_fps=4.0, min_confidence=0.60, filter_background_text=True),
    )
    assert len(entries) == 1
    assert entries[0].text == txt
    assert abs(entries[0].start_sec - 0.40) <= 0.10
    assert abs(entries[0].end_sec - 1.60) <= 0.10


def test_state_inference_splits_sustained_change_and_ignores_transient() -> None:
    from dataclasses import dataclass

    from subtitle_ocr.core.measurements import BoxVisualStats, build_det_box
    from subtitle_ocr.core.coreml_static import decode_ctc_with_spaces
    from subtitle_ocr.core.observations import Reading, Sample
    from subtitle_ocr.core.temporal_fusion import synthesize_aligned_line_views
    from subtitle_ocr.core.timeline import infer_events
    from subtitle_ocr.models import VideoMeta

    chars = ["blank", "我", "七", "十", "一", "五", " "]
    c2i = {c: i for i, c in enumerate(chars)}

    def _probs_for(seq: str, conf: float = 0.99) -> np.ndarray:
        arr = np.zeros((16, len(chars)), dtype=np.float32)
        arr[:, 0] = 0.995
        for k, ch in enumerate(seq):
            t = 2 + k * 3
            arr[t] = 0.0
            arr[t, c2i[ch]] = conf
            arr[t, 0] = max(0.0, 1.0 - conf)
        return arr

    @dataclass(slots=True)
    class _FakeProb:
        probs: np.ndarray
        valid_steps: int
        resized_w: int = 120
        bucket_w: int = 192

    class _FakeConflictEngine:
        character_list = chars

        def run_rec_probs_batch(self, crops_bgr: list[np.ndarray]) -> list[_FakeProb]:
            out: list[_FakeProb] = []
            for c in crops_bgr:
                # Blue channel value distinguishes Cue 71 (<= 110) vs Cue 75 (> 110)
                val = float(np.mean(c[:, :, 0]))
                seq = "我七十一" if val <= 110.0 else "我七十五"
                out.append(_FakeProb(probs=_probs_for(seq), valid_steps=16))
            return out

    # Synthetic 25fps ROI frames: 0.00..1.00 = Cue 71 (blue ~40), 1.00..2.00 = Cue 75 (blue ~220)
    rw, rh = 240, 80
    native_split: list[tuple[float, np.ndarray]] = []
    for fi in range(55):
        ts = fi * 0.04
        b_val = 40 if ts < 0.999 else 220
        native_split.append((ts, np.full((rh, rw, 3), (b_val, 80, 80), dtype=np.uint8)))

    quad = np.array([[20, 10], [220, 10], [220, 60], [20, 60]], dtype=np.float32)
    vis = BoxVisualStats(
        p95=200.0,
        p05=20.0,
        p50=40.0,
        contrast=180.0,
        grad95=90.0,
        light_fg_bgr=np.array([220.0, 220.0, 220.0], dtype=np.float32),
        dark_fg_bgr=np.array([20.0, 20.0, 20.0], dtype=np.float32),
        pixel_samples=np.zeros((4, 3), dtype=np.uint8),
        v_p95=200.0,
        outline_score=0.5,
        edge_hash=1,
    )
    det_box = build_det_box(quad, rw, rh, vis)
    assert det_box is not None

    coarse_ts = [round(0.1 + 0.2 * i, 3) for i in range(10)]  # 0.1 .. 1.9
    # Also construct a second event with ONLY a 1-frame glitch at t=0.9 (index 4) -> must NOT split!
    native_glitch: list[tuple[float, np.ndarray]] = []
    for fi in range(55):
        ts = fi * 0.04
        b_val = 220 if abs(ts - 0.90) <= 0.025 else 40
        native_glitch.append((ts, np.full((rh, rw, 3), (b_val, 80, 80), dtype=np.uint8)))

    engine = _FakeConflictEngine()
    pipe = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=Path("/usr/bin/true"))  # type: ignore[arg-type]
    meta = VideoMeta(path=Path("split.mkv"), width=rw, height=rh, fps=25.0, duration_sec=2.2)
    lb = ConsensusLineBox(band_idx=0, line_order=0, x1=16, y1=8, x2=224, y2=62)

    def recognize(frames):
        images = [min(frames, key=lambda p: abs(p[0] - t))[1] for t in coarse_ts]
        samples = []
        for i, prob in enumerate(engine.run_rec_probs_batch(images)):
            txt, conf = decode_ctc_with_spaces(prob.probs[None], [prob.valid_steps], chars)[0]
            samples.append(Sample(i, coarse_ts[i], [Reading(det_box, txt, conf)]))
        events = infer_events(RoiRole.MAIN, samples, [s.readings for s in samples], 5, 0., 2.)
        views = {
            e.event_idx: [synthesize_aligned_line_views([images[j] for j in e.frame_indices], lb)]
            for e in events
        }
        return readout.read_events(pipe.ocr_engine,
            meta, {RoiRole.MAIN: events}, {RoiRole.MAIN: views}, [],
            OcrSettings(min_confidence=.95, filter_background_text=False), None, None,
        )

    out_split = recognize(native_split)
    assert len(out_split) == 2
    assert out_split[0].text == "我七十一" and out_split[1].text == "我七十五"
    assert abs(out_split[0].start_sec - 0.0) <= 0.05
    assert abs(out_split[0].end_sec - 1.00) <= 0.05
    assert abs(out_split[1].start_sec - 1.00) <= 0.05
    assert abs(out_split[1].end_sec - 2.00) <= 0.05

    out_glitch = recognize(native_glitch)
    assert len(out_glitch) == 1
    assert out_glitch[0].text == "我七十一"
    assert (out_glitch[0].start_sec, out_glitch[0].end_sec) == (0., 2.)


def test_pipeline_seamless_single_char_bilingual_and_long_numeric_switch_e2e(
    tmp_path: Path,
) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    font_path = next(
        (
            p
            for p in (
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "C:/Windows/Fonts/msyh.ttc",
                "C:/Windows/Fonts/simhei.ttf",
            )
            if Path(p).exists()
        ),
        None,
    )
    font = ImageFont.truetype(font_path, 36) if font_path is not None else ImageFont.load_default()

    cues = [
        (0.40, 1.60, ["我七十一", "I'm 71."]),
        (1.60, 2.80, ["我七十五", "I'm 75."]),
        (3.10, 3.90, ["第1次警告，不要再让我看到你"]),
        (3.90, 4.70, ["第2次警告，不要再让我看到你"]),
    ]
    mp4_path = tmp_path / "seamless_single_char_switch.mp4"
    width, height, fps, total_sec = 1280, 720, 25, 5.0
    cmd = [
        str(ff),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(int(round(total_sec * fps))):
        t = fi / float(fps)
        img = Image.new("RGB", (width, height), color=(20, 24, 30))
        draw = ImageDraw.Draw(img)
        for cs, ce, lines in cues:
            if cs <= t < ce:
                y = 556 if len(lines) == 2 else 592
                for ln in lines:
                    bb = draw.textbbox((0, 0), ln, font=font, stroke_width=2)
                    tw = bb[2] - bb[0]
                    draw.text(
                        ((width - tw) // 2, y),
                        ln,
                        font=font,
                        fill=(255, 255, 255),
                        stroke_width=2,
                        stroke_fill=(0, 0, 0),
                    )
                    y += 52
                break
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    engine = OcrEngine(use_gpu=True, model_variant="medium")
    pipeline = SubtitleOcrPipeline(ocr_engine=engine, ffmpeg_path=ff)
    entries = pipeline.run(
        video_path=mp4_path,
        rois={RoiRole.MAIN: NormalizedRect(0.05, 0.72, 0.90, 0.25)},
        settings=OcrSettings(sample_fps=5.0, min_confidence=0.80, filter_background_text=False),
    )

    assert len(entries) == 4, f"Expected 4 distinct cues, got: {entries}"
    expected_texts = [
        "我七十一\nI'm 71.",
        "我七十五\nI'm 75.",
        "第1次警告，不要再让我看到你",
        "第2次警告，不要再让我看到你",
    ]
    for got, (exp_s, exp_e, _), exp_t in zip(entries, cues, expected_texts):
        assert text_similarity(got.text, exp_t) >= 0.95 or got.text == exp_t, (
            f"Unexpected text {got.text!r} vs {exp_t!r}"
        )
        assert abs(got.start_sec - exp_s) <= 0.12, f"Start drift: {got.start_sec} vs {exp_s}"
        assert abs(got.end_sec - exp_e) <= 0.12, f"End drift: {got.end_sec} vs {exp_e}"


def test_format_stage1_progress_msg_variants() -> None:
    assert (
        _format_stage1_progress_msg(
            done_items=0,
            sample_fps=5.0,
            role_count=1,
            span_sec=6354.0,
            has_known_span=True,
        )
        == "阶段 1/3：扫描字幕并初步识别文字（5 fps · 00:00:00 / 01:45:54）"
    )
    assert (
        _format_stage1_progress_msg(
            done_items=600,
            sample_fps=5.0,
            role_count=2,
            span_sec=6354.0,
            has_known_span=True,
        )
        == "阶段 1/3：扫描字幕并初步识别文字（5 fps · 00:01:00 / 01:45:54）"
    )
    assert (
        _format_stage1_progress_msg(
            done_items=999999,
            sample_fps=5.0,
            role_count=1,
            span_sec=6354.0,
            has_known_span=True,
        )
        == "阶段 1/3：扫描字幕并初步识别文字（5 fps · 01:45:54 / 01:45:54）"
    )
    assert (
        _format_stage1_progress_msg(
            done_items=50,
            sample_fps=5.0,
            role_count=1,
            span_sec=1.0,
            has_known_span=False,
        )
        == "阶段 1/3：扫描字幕并初步识别文字（5 fps · 00:00:10）"
    )


def test_stage1_progress_monotonic_under_out_of_order_shards(monkeypatch) -> None:
    import threading

    from subtitle_ocr.models import VideoMeta

    saw_nonzero_progress = threading.Event()
    dummy_frame = np.zeros((32, 64, 3), dtype=np.uint8)

    def _fake_stream_roi_frames_sharded(**kwargs):
        # Simulate Shard 3 (3/4 into a 01:45:54 video) yielding frames first
        for i in range(25):
            ts = 4765.5 + i * (16.5 / 24.0)  # 01:19:25 .. 01:19:42
            yield 23828 + i, ts, {RoiRole.MAIN: dummy_frame}

        assert saw_nonzero_progress.wait(timeout=2.0)

        # Then Shard 0 yields frames from the beginning of the video
        for i in range(25):
            ts = 0.1 + i * 0.2
            yield i, ts, {RoiRole.MAIN: dummy_frame}

    class _FakeStage1Engine:
        det_gpu_workers = 1
        supports_async_gpu_pipeline = True

        def prepare_det_item(self, frame_bgr: np.ndarray):
            return None

    monkeypatch.setattr(
        scan, "stream_roi_frames_sharded", _fake_stream_roi_frames_sharded
    )

    pipe = SubtitleOcrPipeline(
        ocr_engine=_FakeStage1Engine(),  # type: ignore[arg-type]
        ffmpeg_path=Path("/usr/bin/true"),
    )
    meta = VideoMeta(
        path=Path("long_movie.mkv"),
        width=1920,
        height=1080,
        fps=25.0,
        duration_sec=6354.0,
    )
    progress_updates: list[tuple[float, str]] = []

    def _on_progress(pct: float, msg: str) -> None:
        progress_updates.append((pct, msg))
        if pct > 0.0:
            saw_nonzero_progress.set()

    raw_records = scan.detect_samples(pipe.ocr_engine, pipe.ffmpeg_path,
        video_path=Path("long_movie.mkv"),
        meta=meta,
        pixel_rects={RoiRole.MAIN: (0, 800, 1920, 200)},
        settings=OcrSettings(sample_fps=5.0),
        safe_start=0.0,
        safe_end=6354.0,
        span_sec=6354.0,
        hdr_lut=None,
        cancel_event=None,
        on_progress=_on_progress,
    )

    assert saw_nonzero_progress.is_set()
    assert raw_records is not None
    assert len(raw_records[RoiRole.MAIN]) == 50

    assert progress_updates
    pcts = [pct for pct, _ in progress_updates]
    assert pcts == sorted(pcts)

    scanned_secs: list[int] = []
    for _pct, msg in progress_updates:
        assert "01:19:" not in msg
        assert msg.startswith("阶段 1/3：扫描字幕并初步识别文字（5 fps · ")
        assert msg.endswith("/ 01:45:54）")
        tc = msg.split(" · ", 1)[1].split(" /", 1)[0]
        hh, mm, ss = (int(part) for part in tc.split(":"))
        sec = hh * 3600 + mm * 60 + ss
        assert sec <= 10
        scanned_secs.append(sec)
    assert scanned_secs == sorted(scanned_secs)


def test_consensus_merges_cross_band_overlapping_rows() -> None:
    from subtitle_ocr.core.measurements import BoxVisualStats, build_det_box
    from subtitle_ocr.core.visual_tracker import VisualSubtitleEvent

    rw, rh = 1705, 120
    vis = BoxVisualStats(
        p95=250.0,
        p05=10.0,
        p50=30.0,
        contrast=240.0,
        grad95=800.0,
        light_fg_bgr=np.array([240.0, 240.0, 240.0], dtype=np.float32),
        dark_fg_bgr=np.array([15.0, 15.0, 15.0], dtype=np.float32),
        pixel_samples=np.zeros((4, 3), dtype=np.uint8),
        v_p95=250.0,
        outline_score=0.8,
        edge_hash=123,
    )

    def _det(px1: float, py1: float, px2: float, py2: float):
        quad = np.array([[px1, py1], [px2, py1], [px2, py2], [px1, py2]], dtype=np.float32)
        db = build_det_box(quad, rw, rh, vis)
        assert db is not None
        return db

    ev = VisualSubtitleEvent(
        role=RoiRole.MAIN,
        event_idx=0,
        start_sec=0.0,
        end_sec=0.8,
        first_seen_t=0.1,
        last_seen_t=0.7,
        prev_diff_t=None,
        next_diff_t=None,
        abut_prev=False,
        abut_next=False,
        frame_indices=[0, 1, 2, 3],
        timestamps=[0.1, 0.3, 0.5, 0.7],
        band_boxes_per_frame=[
            {0: [_det(686, 0, 1038, 72)], 1: [_det(550, 65, 1167, 120)]},
            {0: [_det(686, 0, 1038, 72)], 1: [_det(550, 65, 1167, 120)]},
            {0: [_det(686, 0, 1038, 72)], 1: [_det(550, 65, 1167, 120)]},
            {0: [_det(686, 0, 1038, 72)], 2: [_det(554, 69, 1169, 120)]},
        ],
        band_polarities={0: "light", 1: "light", 2: "light"},
        interior_timestamps=[0.3, 0.5],
    )

    from subtitle_ocr.core.temporal_fusion import compute_consensus_line_boxes
    probe_boxes = compute_consensus_line_boxes(ev.band_boxes_per_frame, rw, rh, ev.band_polarities)
    assert len(probe_boxes) == 2
    assert probe_boxes[0].band_idx == 0 and probe_boxes[0].y2 <= 74
    assert probe_boxes[1].band_idx == 1 and probe_boxes[1].y1 >= 63


def test_stage3_bucket_first_contiguous_grouping_and_cached_order() -> None:
    from dataclasses import dataclass

    from subtitle_ocr.core.coreml_static import REC_IMG_HEIGHT, select_rec_width_bucket
    from subtitle_ocr.core.temporal_fusion import AlignedLineViews
    from subtitle_ocr.core.visual_tracker import VisualSubtitleEvent
    from subtitle_ocr.models import VideoMeta

    chars = ["blank", "A", "B", "C", " "]
    c2i = {c: i for i, c in enumerate(chars)}

    @dataclass(slots=True)
    class _FakeProb:
        probs: np.ndarray
        valid_steps: int
        resized_w: int
        bucket_w: int

    def _mk_probs(ch: str) -> np.ndarray:
        arr = np.zeros((8, len(chars)), dtype=np.float32)
        arr[:, 0] = 0.99
        arr[3, :] = 0.0
        arr[3, c2i[ch]] = 0.99
        arr[3, 0] = 0.01
        return arr

    class _SpyBucketEngine:
        character_list = chars
        cached_rec_buckets = [320]

        def __init__(self) -> None:
            self.call_buckets: list[int] = []

        def run_rec_probs_batch(self, crops_bgr: list[np.ndarray]) -> list[_FakeProb]:
            seen_bws: set[int] = set()
            out: list[_FakeProb] = []
            for crop in crops_bgr:
                ch, cw = crop.shape[:2]
                rw = max(1, int(np.ceil(REC_IMG_HEIGHT * (cw / float(ch)))))
                bw = select_rec_width_bucket(rw)
                seen_bws.add(bw)
                tag = {192: "A", 320: "B", 480: "C"}[bw]
                out.append(_FakeProb(probs=_mk_probs(tag), valid_steps=8, resized_w=rw, bucket_w=bw))
            assert len(seen_bws) == 1, f"Mixed buckets in single Stage 3 batch: {seen_bws}"
            self.call_buckets.append(next(iter(seen_bws)))
            return out

    # Build 130 events (> _STAGE3_EVENT_CHUNK=64) alternating across buckets 192, 320, 480
    rw, rh = 600, 80
    widths = [120, 240, 400]  # -> buckets 192, 320, 480
    events: list[VisualSubtitleEvent] = []
    line_views: dict[int, list[AlignedLineViews]] = {}
    for ev_idx in range(130):
        w = widths[ev_idx % 3]
        t0 = ev_idx * 1.0
        events.append(
            VisualSubtitleEvent(
                role=RoiRole.MAIN,
                event_idx=ev_idx,
                start_sec=t0,
                end_sec=t0 + 0.8,
                first_seen_t=t0 + 0.1,
                last_seen_t=t0 + 0.7,
                prev_diff_t=None,
                next_diff_t=None,
                abut_prev=False,
                abut_next=False,
                frame_indices=[ev_idx],
                timestamps=[t0 + 0.4],
                band_boxes_per_frame=[{}],
                band_polarities={0: "light"},
                interior_timestamps=[t0 + 0.4],
            )
        )
        lb = ConsensusLineBox(band_idx=0, line_order=0, x1=10, y1=10, x2=10 + w, y2=58)
        crop = np.full((48, w, 3), 128, dtype=np.uint8)
        line_views[ev_idx] = [
            AlignedLineViews(
                line_box=lb,
                views=[crop, crop, crop],
                weights=[0.4, 0.3, 0.3],
                has_cleaned_view=False,
            )
        ]

    spy = _SpyBucketEngine()
    pipe = SubtitleOcrPipeline(ocr_engine=spy, ffmpeg_path=Path("/usr/bin/true"))  # type: ignore[arg-type]
    meta = VideoMeta(path=Path("bucket_test.mp4"), width=rw, height=rh, fps=25.0, duration_sec=135.0)
    entries = readout.read_events(pipe.ocr_engine,
        meta=meta,
        events_by_role={RoiRole.MAIN: events},
        line_views_by_role={RoiRole.MAIN: line_views},
        ambiguous_boundaries=[],
        settings=OcrSettings(min_confidence=0.80, filter_background_text=False),
        cancel_event=None,
        on_progress=None,
    )

    assert len(entries) == 130
    assert [e.text for e in entries[:3]] == ["A", "B", "C"]
    # Cached bucket 320 must run first, and each bucket must appear in ONE contiguous block
    assert spy.call_buckets[0] == 320
    compressed: list[int] = []
    for bw in spy.call_buckets:
        if not compressed or compressed[-1] != bw:
            compressed.append(bw)
    assert len(compressed) == len(set(compressed)) == 3


def test_stage2_out_of_order_chunk_completion_parity(monkeypatch) -> None:
    import time

    from subtitle_ocr.core.measurements import BoxVisualStats, build_det_box
    from subtitle_ocr.core.visual_tracker import VisualSubtitleEvent
    from subtitle_ocr.models import VideoMeta

    rw, rh = 320, 80
    quad = np.array([[40, 16], [280, 16], [280, 64], [40, 64]], dtype=np.float32)
    vis = BoxVisualStats(
        p95=240.0,
        p05=15.0,
        p50=30.0,
        contrast=225.0,
        grad95=600.0,
        light_fg_bgr=np.array([240.0, 240.0, 240.0], dtype=np.float32),
        dark_fg_bgr=np.array([15.0, 15.0, 15.0], dtype=np.float32),
        pixel_samples=np.zeros((4, 3), dtype=np.uint8),
        v_p95=240.0,
        outline_score=0.8,
        edge_hash=1,
    )
    det_box = build_det_box(quad, rw, rh, vis)
    assert det_box is not None

    # Create 2 events separated by > _STAGE2_COALESCE_GAP_SEC (2.5s) so Stage 2 builds 2 chunks
    def _make_events() -> list[VisualSubtitleEvent]:
        return [
            VisualSubtitleEvent(
                role=RoiRole.MAIN,
                event_idx=0,
                start_sec=0.4,
                end_sec=1.6,
                first_seen_t=0.5,
                last_seen_t=1.5,
                prev_diff_t=0.3,
                next_diff_t=1.7,
                abut_prev=False,
                abut_next=False,
                frame_indices=[2, 3, 4, 5, 6, 7],
                timestamps=[0.5, 0.7, 0.9, 1.1, 1.3, 1.5],
                band_boxes_per_frame=[{0: [det_box]} for _ in range(6)],
                band_polarities={0: "light"},
                interior_timestamps=[0.7, 0.9, 1.1, 1.3],
            ),
            VisualSubtitleEvent(
                role=RoiRole.MAIN,
                event_idx=1,
                start_sec=10.4,
                end_sec=11.6,
                first_seen_t=10.5,
                last_seen_t=11.5,
                prev_diff_t=10.3,
                next_diff_t=11.7,
                abut_prev=False,
                abut_next=False,
                frame_indices=[52, 53, 54, 55, 56, 57],
                timestamps=[10.5, 10.7, 10.9, 11.1, 11.3, 11.5],
                band_boxes_per_frame=[{0: [det_box]} for _ in range(6)],
                band_polarities={0: "light"},
                interior_timestamps=[10.7, 10.9, 11.1, 11.3],
            ),
        ]

    blank_frame = np.full((rh, rw, 3), 24, dtype=np.uint8)
    cue0_frame = blank_frame.copy()
    cue1_frame = blank_frame.copy()
    import cv2

    cv2.putText(cue0_frame, "FIRST", (80, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2)
    cv2.putText(cue1_frame, "SECOND", (70, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2)

    def _render_at(ts: float) -> np.ndarray:
        if 0.44 <= ts < 1.60:
            return cue0_frame
        if 10.44 <= ts < 11.60:
            return cue1_frame
        return blank_frame

    delay_first_chunk = {"enabled": False}

    def _fake_extract_window(**kwargs):
        s = float(kwargs["start_sec"])
        e = float(kwargs["end_sec"])
        if delay_first_chunk["enabled"] and s < 5.0:
            time.sleep(0.15)
        out: list[tuple[float, np.ndarray]] = []
        t = s
        while t <= e + 1e-6:
            out.append((round(t, 4), _render_at(t)))
            t += 0.04
        return out

    monkeypatch.setattr(event_windows, "extract_window_frames", _fake_extract_window)

    meta = VideoMeta(path=Path("ooo.mp4"), width=rw, height=rh, fps=25.0, duration_sec=13.0)
    settings = OcrSettings(sample_fps=5.0, enable_boundary_refine=True)

    evs_inorder = _make_events()
    lv_inorder, amb_inorder = event_windows.measure_events(Path("/usr/bin/true"),
        video_path=Path("ooo.mp4"),
        meta=meta,
        pixel_rects={RoiRole.MAIN: (0, 0, rw, rh)},
        events_by_role={RoiRole.MAIN: evs_inorder},
        settings=settings,
        safe_start=0.0,
        safe_end=13.0,
        hdr_lut=None,
        cancel_event=None,
        on_progress=None,
    )

    delay_first_chunk["enabled"] = True
    evs_ooo = _make_events()
    lv_ooo, amb_ooo = event_windows.measure_events(Path("/usr/bin/true"),
        video_path=Path("ooo.mp4"),
        meta=meta,
        pixel_rects={RoiRole.MAIN: (0, 0, rw, rh)},
        events_by_role={RoiRole.MAIN: evs_ooo},
        settings=settings,
        safe_start=0.0,
        safe_end=13.0,
        hdr_lut=None,
        cancel_event=None,
        on_progress=None,
    )

    assert len(amb_inorder) == len(amb_ooo) == 0
    for a, b in zip(evs_inorder, evs_ooo, strict=True):
        assert abs(a.start_sec - b.start_sec) < 1e-6
        assert abs(a.end_sec - b.end_sec) < 1e-6
    for idx in (0, 1):
        v_a = lv_inorder[RoiRole.MAIN][idx][0].views
        v_b = lv_ooo[RoiRole.MAIN][idx][0].views
        assert len(v_a) == len(v_b)
        for arr_a, arr_b in zip(v_a, v_b, strict=True):
            assert np.array_equal(arr_a, arr_b)


def test_select_nearest_frame_index_deterministic_ties_across_framerates() -> None:
    # 1) Exact-midpoint ties on 25/30/60->25fps (sample_fps=5,3,1) and 24fps (sample_fps=8)
    cases = [
        (25.0, [0.5 / 5.0 + k * 0.2 for k in range(25)]),
        (25.0, [0.5 / 3.0 + k / 3.0 for k in range(25)]),
        (25.0, [0.5 + float(k) for k in range(10)]),
        (24.0, [0.5 / 8.0 + k / 8.0 for k in range(24)]),
    ]
    for fps_val, targets in cases:
        for target_t in targets:
            lo = int(np.floor(target_t * fps_val))
            hi = lo + 1
            base_arr = np.array([lo / fps_val, hi / fps_val], dtype=np.float64)
            # Only verify tie cases where target_t sits halfway between lo and hi
            if abs(abs(base_arr[0] - target_t) - abs(base_arr[1] - target_t)) > 1e-9:
                continue
            for jitter in (0.0, -1e-12, 1e-12, -1e-8, 1e-8):
                # Even if hi is 1e-8s closer due to floating-point jitter, tie must break earlier (index 0)
                jittered_arr = np.array([lo / fps_val + jitter, hi / fps_val], dtype=np.float64)
                assert _select_nearest_frame_index(jittered_arr, target_t) == 0
                assert _select_nearest_frame_index(base_arr, target_t + jitter) == 0

    # 2) Unsorted frame timestamps must still select index of earliest tied timestamp
    unsorted_arr = np.array([319.32, 319.28 - 1e-12, 319.24], dtype=np.float64)
    assert _select_nearest_frame_index(unsorted_arr, 319.30) == 1

    # 3) 23.976fps closest non-ties (~41.7 us apart) must NOT be collapsed as ties,
    #    while odd-frame midpoints 0.5 * (sub_s + sub_e) must deterministically pick earlier.
    fps_ntsc = 24000.0 / 1001.0
    ntsc_frames = np.array([1000 / fps_ntsc, 1001 / fps_ntsc], dtype=np.float64)
    ntsc_mid = 0.5 * (ntsc_frames[0] + ntsc_frames[1])
    assert _select_nearest_frame_index(ntsc_frames, ntsc_mid + 2.083e-5) == 1
    assert _select_nearest_frame_index(ntsc_frames, ntsc_mid - 2.083e-5) == 0
    for jitter in (0.0, -1e-12, 1e-12):
        assert _select_nearest_frame_index(ntsc_frames, ntsc_mid + jitter) == 0


def test_stage2_short_25fps_cue_tie_break_invariant_to_ulp_jitter(monkeypatch) -> None:
    from subtitle_ocr.core.measurements import BoxVisualStats, build_det_box
    from subtitle_ocr.core.visual_tracker import VisualSubtitleEvent
    from subtitle_ocr.models import VideoMeta

    rw, rh = 320, 80
    quad = np.array([[40, 16], [280, 16], [280, 64], [40, 64]], dtype=np.float32)
    vis = BoxVisualStats(
        p95=240.0,
        p05=15.0,
        p50=30.0,
        contrast=225.0,
        grad95=600.0,
        light_fg_bgr=np.array([240.0, 240.0, 240.0], dtype=np.float32),
        dark_fg_bgr=np.array([15.0, 15.0, 15.0], dtype=np.float32),
        pixel_samples=np.zeros((4, 3), dtype=np.uint8),
        v_p95=240.0,
        outline_score=0.8,
        edge_hash=1,
    )
    det_box = build_det_box(quad, rw, rh, vis)
    assert det_box is not None

    blank_frame = np.full((rh, rw, 3), 24, dtype=np.uint8)
    active_frame = blank_frame.copy()
    active_frame[20:60, 60:260] = 245

    jitter_state = {"dt": 0.0}

    def _fake_extract_window(**kwargs):
        dt = jitter_state["dt"]
        return [
            (319.04, blank_frame),
            (319.08 + dt, active_frame),
            (319.12, blank_frame),
            (319.24, blank_frame),
            (319.28 + dt, active_frame),
            (319.32, blank_frame),
        ]

    monkeypatch.setattr(event_windows, "extract_window_frames", _fake_extract_window)

    meta = VideoMeta(path=Path("tie25.mp4"), width=rw, height=rh, fps=25.0, duration_sec=330.0)
    settings = OcrSettings(sample_fps=5.0, enable_boundary_refine=False)

    for dt in (-1e-12, 0.0, 1e-12):
        jitter_state["dt"] = dt
        ev = VisualSubtitleEvent(
            role=RoiRole.MAIN,
            event_idx=0,
            start_sec=319.00,
            end_sec=319.40,
            first_seen_t=319.10,
            last_seen_t=319.30,
            prev_diff_t=318.90,
            next_diff_t=319.50,
            abut_prev=False,
            abut_next=False,
            frame_indices=[1595, 1596],
            timestamps=[319.10, 319.30],
            band_boxes_per_frame=[{0: [det_box]}, {0: [det_box]}],
            band_polarities={0: "light"},
            interior_timestamps=[319.10, 319.30],
        )
        line_views, _ = event_windows.measure_events(Path("/usr/bin/true"),
            video_path=Path("tie25.mp4"),
            meta=meta,
            pixel_rects={RoiRole.MAIN: (0, 0, rw, rh)},
            events_by_role={RoiRole.MAIN: [ev]},
            settings=settings,
            safe_start=0.0,
            safe_end=330.0,
            hdr_lut=None,
            cancel_event=None,
            on_progress=None,
        )
        views = line_views[RoiRole.MAIN][0][0].views
        assert len(views) == 2
        assert float(views[0].max()) >= 200.0
        assert float(views[1].max()) >= 200.0


def test_stage2_backpressure_deadlock_free_and_pre_downscales_crops(monkeypatch) -> None:
    import time

    import cv2

    from subtitle_ocr.core.measurements import BoxVisualStats, build_det_box
    from subtitle_ocr.core.coreml_static import REC_IMG_HEIGHT
    from subtitle_ocr.core.visual_tracker import VisualSubtitleEvent
    from subtitle_ocr.models import VideoMeta

    # 4K-like oversized line box height (> 48px) to exercise post-synthesis pre-downscaling
    rw, rh = 1200, 180
    quad = np.array([[100, 20], [1100, 20], [1100, 160], [100, 160]], dtype=np.float32)
    vis = BoxVisualStats(
        p95=235.0,
        p05=20.0,
        p50=35.0,
        contrast=215.0,
        grad95=500.0,
        light_fg_bgr=np.array([235.0, 235.0, 235.0], dtype=np.float32),
        dark_fg_bgr=np.array([20.0, 20.0, 20.0], dtype=np.float32),
        pixel_samples=np.zeros((4, 3), dtype=np.uint8),
        v_p95=235.0,
        outline_score=0.7,
        edge_hash=1,
    )
    det_box = build_det_box(quad, rw, rh, vis)
    assert det_box is not None

    # Create a long event spanning > 16s so it splits across >= 2 chunks, plus a second event
    # separated by > 2.5s and a uniform low-margin boundary so ambiguous crops are emitted too.
    def _make_events() -> list[VisualSubtitleEvent]:
        int_ts_long = [0.6 + 2.0 * i for i in range(9)]  # 0.6 .. 16.6 (spans chunks)
        all_ts_long = [0.4, *int_ts_long, 16.8]
        return [
            VisualSubtitleEvent(
                role=RoiRole.MAIN,
                event_idx=0,
                start_sec=0.3,
                end_sec=16.9,
                first_seen_t=0.4,
                last_seen_t=16.8,
                prev_diff_t=0.2,
                next_diff_t=17.0,
                abut_prev=False,
                abut_next=False,
                frame_indices=list(range(len(all_ts_long))),
                timestamps=all_ts_long,
                band_boxes_per_frame=[{0: [det_box]} for _ in all_ts_long],
                band_polarities={0: "light"},
                interior_timestamps=int_ts_long,
            ),
            VisualSubtitleEvent(
                role=RoiRole.MAIN,
                event_idx=1,
                start_sec=22.4,
                end_sec=23.6,
                first_seen_t=22.5,
                last_seen_t=23.5,
                prev_diff_t=22.3,
                next_diff_t=23.7,
                abut_prev=False,
                abut_next=False,
                frame_indices=[100, 101, 102, 103],
                timestamps=[22.5, 22.7, 23.3, 23.5],
                band_boxes_per_frame=[{0: [det_box]} for _ in range(4)],
                band_polarities={0: "light"},
                interior_timestamps=[22.7, 23.3],
            ),
        ]

    blank_frame = np.full((rh, rw, 3), 24, dtype=np.uint8)
    long_frame = blank_frame.copy()
    cv2.putText(long_frame, "SPAN LINE", (150, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (245, 245, 245), 3)
    # Near-blank uniform second cue yields zero-gradient ambiguous margin < 0.15
    amb_frame = np.full((rh, rw, 3), 26, dtype=np.uint8)

    delay_first = {"enabled": False}

    def _fake_extract_window(**kwargs):
        s = float(kwargs["start_sec"])
        e = float(kwargs["end_sec"])
        if delay_first["enabled"] and s < 5.0:
            time.sleep(0.08)
        out: list[tuple[float, np.ndarray]] = []
        t = s
        while t <= e + 1e-6:
            if 0.35 <= t < 16.95:
                out.append((round(t, 4), long_frame))
            elif 22.45 <= t < 23.65:
                out.append((round(t, 4), amb_frame))
            else:
                out.append((round(t, 4), blank_frame))
            t += 0.2
        return out

    monkeypatch.setattr(event_windows, "extract_window_frames", _fake_extract_window)

    meta = VideoMeta(path=Path("bp.mp4"), width=rw, height=rh, fps=25.0, duration_sec=26.0)
    settings = OcrSettings(sample_fps=5.0, enable_boundary_refine=True)

    evs_unlim = _make_events()
    lv_unlim, amb_unlim = event_windows.measure_events(Path("/usr/bin/true"),
        video_path=Path("bp.mp4"),
        meta=meta,
        pixel_rects={RoiRole.MAIN: (0, 0, rw, rh)},
        events_by_role={RoiRole.MAIN: evs_unlim},
        settings=settings,
        safe_start=0.0,
        safe_end=26.0,
        hdr_lut=None,
        cancel_event=None,
        on_progress=None,
    )

    # Extreme 1-byte backpressure + out-of-order chunks must still finish with identical output
    delay_first["enabled"] = True
    monkeypatch.setattr(event_windows, "_resolve_stage2_max_pending_bytes", lambda: 1)
    evs_bp = _make_events()
    lv_bp, amb_bp = event_windows.measure_events(Path("/usr/bin/true"),
        video_path=Path("bp.mp4"),
        meta=meta,
        pixel_rects={RoiRole.MAIN: (0, 0, rw, rh)},
        events_by_role={RoiRole.MAIN: evs_bp},
        settings=settings,
        safe_start=0.0,
        safe_end=26.0,
        hdr_lut=None,
        cancel_event=None,
        on_progress=None,
    )

    assert len(lv_bp[RoiRole.MAIN]) == 2
    for ev_u, ev_b in zip(evs_unlim, evs_bp, strict=True):
        assert abs(ev_u.start_sec - ev_b.start_sec) < 1e-6
        assert abs(ev_u.end_sec - ev_b.end_sec) < 1e-6

    for ev_idx in (0, 1):
        views_u = lv_unlim[RoiRole.MAIN][ev_idx][0].views
        views_b = lv_bp[RoiRole.MAIN][ev_idx][0].views
        assert len(views_u) == len(views_b) >= 1
        for vu, vb in zip(views_u, views_b, strict=True):
            assert vu.shape[0] == REC_IMG_HEIGHT
            assert np.array_equal(vu, vb)

    assert len(amb_unlim) == len(amb_bp) >= 1
    for au, ab in zip(amb_unlim, amb_bp, strict=True):
        assert len(au.crops_per_frame) == len(ab.crops_per_frame) >= 2
        for fc_u, fc_b in zip(au.crops_per_frame, ab.crops_per_frame, strict=True):
            for cu, cb in zip(fc_u, fc_b, strict=True):
                assert cu.shape[0] == REC_IMG_HEIGHT
                assert cu.base is None
                assert np.array_equal(cu, cb)


def test_stage3_streaming_bucket_byte_order_and_direct_text_ambiguous() -> None:
    from collections.abc import Iterable, Iterator, Sequence
    from dataclasses import dataclass

    from subtitle_ocr.core.coreml_static import REC_IMG_HEIGHT
    from subtitle_ocr.core.event_windows import AmbiguousBoundary
    from subtitle_ocr.core.temporal_fusion import AlignedLineViews
    from subtitle_ocr.core.visual_tracker import VisualSubtitleEvent
    from subtitle_ocr.models import VideoMeta

    chars = ["blank", "A", "B", "C", " "]
    c2i = {c: i for i, c in enumerate(chars)}

    @dataclass(slots=True)
    class _FakeProb:
        probs: np.ndarray
        valid_steps: int
        resized_w: int
        bucket_w: int

    def _mk_probs(ch: str) -> np.ndarray:
        arr = np.zeros((8, len(chars)), dtype=np.float32)
        arr[:, 0] = 0.99
        arr[3, :] = 0.0
        arr[3, c2i[ch]] = 0.99
        arr[3, 0] = 0.01
        return arr

    def _tag_for_bw(bw: int) -> str:
        return {192: "A", 320: "B", 480: "C"}[bw]

    class _SpyStreamingEngine:
        character_list = chars
        cached_rec_buckets = [320]

        def __init__(self) -> None:
            self.stream_buckets: list[int] = []
            self.text_batch_sizes: list[int] = []

        def rec_batch_size_for_bucket(self, bucket_w: int) -> int:
            del bucket_w
            return 2

        def iter_rec_probs_bucket(
            self, bucket_w: int, crops_bgr: Iterable[np.ndarray]
        ) -> Iterator[list[_FakeProb]]:
            self.stream_buckets.append(int(bucket_w))
            tag = _tag_for_bw(int(bucket_w))
            batch: list[_FakeProb] = []
            for crop in crops_bgr:
                ch, cw = crop.shape[:2]
                rw = max(1, int(np.ceil(REC_IMG_HEIGHT * (cw / float(ch)))))
                batch.append(_FakeProb(probs=_mk_probs(tag), valid_steps=8, resized_w=rw, bucket_w=int(bucket_w)))
                if len(batch) == 2:
                    yield batch
                    batch = []
            if batch:
                yield batch

        def run_rec_texts_batch(
            self, crops_bgr: Sequence[np.ndarray]
        ) -> list[tuple[str, float]]:
            self.text_batch_sizes.append(len(crops_bgr))
            out: list[tuple[str, float]] = []
            for crop in crops_bgr:
                mean_val = float(np.mean(crop))
                out.append(("A", 0.99) if mean_val > 100.0 else ("", 0.0))
            return out

        def run_rec_probs_batch(self, crops_bgr: list[np.ndarray]) -> list[_FakeProb]:
            raise AssertionError("run_rec_probs_batch should not be called in streaming Stage 3")

    rw, rh = 600, 80
    # Bucket bytes: 320 (cached) runs 1st; uncached 480 (3 events * 4 views * 400w > 192: 1 event * 3 views * 120w) runs 2nd; 192 runs 3rd.
    specs = [
        (320, 240, 3),
        (480, 400, 4),
        (480, 400, 4),
        (480, 400, 4),
        (192, 120, 3),
    ]
    events: list[VisualSubtitleEvent] = []
    line_views: dict[int, list[AlignedLineViews]] = {}
    all_alvs: list[AlignedLineViews] = []
    for ev_idx, (bw_exp, w, n_views) in enumerate(specs):
        del bw_exp
        t0 = ev_idx * 2.0 + 0.5
        events.append(
            VisualSubtitleEvent(
                role=RoiRole.MAIN,
                event_idx=ev_idx,
                start_sec=t0,
                end_sec=t0 + 0.8,
                first_seen_t=t0 + 0.1,
                last_seen_t=t0 + 0.7,
                prev_diff_t=t0 - 0.1,
                next_diff_t=t0 + 0.9,
                abut_prev=False,
                abut_next=False,
                frame_indices=[ev_idx],
                timestamps=[t0 + 0.4],
                band_boxes_per_frame=[{}],
                band_polarities={0: "light"},
                interior_timestamps=[t0 + 0.4],
            )
        )
        lb = ConsensusLineBox(band_idx=0, line_order=0, x1=10, y1=10, x2=10 + w, y2=58)
        crop = np.full((48, w, 3), 128, dtype=np.uint8)
        alv = AlignedLineViews(
            line_box=lb,
            views=[crop.copy() for _ in range(n_views)],
            weights=[1.0 / n_views] * n_views,
            has_cleaned_view=False,
        )
        all_alvs.append(alv)
        line_views[ev_idx] = [alv]

    # Attach an ambiguous appear boundary on event 4 (bucket 192 -> text "A") moving start earlier from 8.5 to 8.40
    lb_amb = line_views[4][0].line_box
    amb = AmbiguousBoundary(
        role=RoiRole.MAIN,
        mode="appear",
        left_idx=None,
        right_idx=4,
        timestamps=[8.36, 8.40, 8.44, 8.48],
        line_boxes=[lb_amb],
        crops_per_frame=[
            [np.full((48, 120, 3), 20, dtype=np.uint8)],
            [np.full((48, 120, 3), 220, dtype=np.uint8)],
            [np.full((48, 120, 3), 220, dtype=np.uint8)],
            [np.full((48, 120, 3), 220, dtype=np.uint8)],
        ],
        old_margin=0.05,
    )

    spy = _SpyStreamingEngine()
    pipe = SubtitleOcrPipeline(ocr_engine=spy, ffmpeg_path=Path("/usr/bin/true"))  # type: ignore[arg-type]
    meta = VideoMeta(path=Path("stream_test.mp4"), width=rw, height=rh, fps=25.0, duration_sec=20.0)
    entries = readout.read_events(pipe.ocr_engine,
        meta=meta,
        events_by_role={RoiRole.MAIN: events},
        line_views_by_role={RoiRole.MAIN: line_views},
        ambiguous_boundaries=[amb],
        settings=OcrSettings(min_confidence=0.80, filter_background_text=False),
        cancel_event=None,
        on_progress=None,
    )

    assert len(entries) == 5
    assert [e.text for e in entries] == ["B", "C", "C", "C", "A"]
    assert spy.stream_buckets == [320, 480, 192]
    assert spy.text_batch_sizes == [4]
    assert all(len(alv.views) == 0 for alv in all_alvs)
    assert abs(entries[4].start_sec - 8.40) <= 0.04


def test_stage3_streaming_phase_shift_narrow_punct_rescue() -> None:
    from collections.abc import Iterable, Iterator, Sequence
    from dataclasses import dataclass

    from subtitle_ocr.core.coreml_static import REC_IMG_HEIGHT
    from subtitle_ocr.core.temporal_fusion import AlignedLineViews
    from subtitle_ocr.core.visual_tracker import VisualSubtitleEvent
    from subtitle_ocr.models import VideoMeta

    chars = ["blank", "I", "l", "'", "A", " "]

    @dataclass(slots=True)
    class _FakeProb:
        probs: np.ndarray
        valid_steps: int
        resized_w: int
        bucket_w: int

    def _mk_squeezed_ill() -> np.ndarray:
        arr = np.zeros((10, len(chars)), dtype=np.float32)
        arr[:, 0] = 0.99
        arr[1, :] = [0.01, 0.87, 0.01, 0.11, 0.0, 0.0]
        arr[2, :] = [0.01, 0.0, 0.88, 0.11, 0.0, 0.0]
        arr[3, :] = [0.99, 0.01, 0.0, 0.0, 0.0, 0.0]
        arr[4, :] = [0.01, 0.0, 0.99, 0.0, 0.0, 0.0]
        return arr

    def _mk_rescued_ill() -> np.ndarray:
        arr = np.zeros((10, len(chars)), dtype=np.float32)
        arr[:, 0] = 0.99
        arr[1, :] = [0.01, 0.99, 0.0, 0.0, 0.0, 0.0]
        arr[2, :] = [0.01, 0.0, 0.0, 0.99, 0.0, 0.0]
        arr[3, :] = [0.01, 0.0, 0.99, 0.0, 0.0, 0.0]
        arr[4, :] = [0.99, 0.01, 0.0, 0.0, 0.0, 0.0]
        arr[5, :] = [0.01, 0.0, 0.99, 0.0, 0.0, 0.0]
        return arr

    def _mk_clean_a() -> np.ndarray:
        arr = np.zeros((8, len(chars)), dtype=np.float32)
        arr[:, 0] = 0.99
        arr[2, :] = [0.01, 0.0, 0.0, 0.0, 0.99, 0.0]
        return arr

    class _SpyPhaseEngine:
        character_list = chars
        cached_rec_buckets = [320]

        def __init__(self) -> None:
            self.calls: list[tuple[int, list[int]]] = []

        def rec_batch_size_for_bucket(self, bucket_w: int) -> int:
            del bucket_w
            return 4

        def iter_rec_probs_bucket(
            self, bucket_w: int, crops_bgr: Iterable[np.ndarray]
        ) -> Iterator[list[_FakeProb]]:
            widths: list[int] = []
            batch: list[_FakeProb] = []
            for crop in crops_bgr:
                ch, cw = crop.shape[:2]
                widths.append(int(cw))
                rw = max(1, int(np.ceil(REC_IMG_HEIGHT * (cw / float(ch)))))
                if int(bucket_w) == 192:
                    probs, vt = _mk_clean_a(), 8
                elif cw >= 244:
                    probs, vt = _mk_rescued_ill(), 10
                else:
                    probs, vt = _mk_squeezed_ill(), 10
                batch.append(_FakeProb(probs=probs, valid_steps=vt, resized_w=rw, bucket_w=int(bucket_w)))
                if len(batch) == 4:
                    yield batch
                    batch = []
            if batch:
                yield batch
            self.calls.append((int(bucket_w), widths))

        def run_rec_texts_batch(self, crops_bgr: Sequence[np.ndarray]) -> list[tuple[str, float]]:
            return [("A", 0.99) for _ in crops_bgr]

        def run_rec_probs_batch(self, crops_bgr: list[np.ndarray]) -> list[_FakeProb]:
            raise AssertionError("run_rec_probs_batch must not be called in streaming Stage 3")

    rw, rh = 600, 80
    ev0 = VisualSubtitleEvent(
        role=RoiRole.MAIN,
        event_idx=0,
        start_sec=1.0,
        end_sec=2.0,
        first_seen_t=1.05,
        last_seen_t=1.95,
        prev_diff_t=0.9,
        next_diff_t=2.1,
        abut_prev=False,
        abut_next=False,
        frame_indices=[0],
        timestamps=[1.5],
        band_boxes_per_frame=[{}],
        band_polarities={0: "light"},
        interior_timestamps=[1.5],
    )
    ev1 = VisualSubtitleEvent(
        role=RoiRole.MAIN,
        event_idx=1,
        start_sec=3.0,
        end_sec=4.0,
        first_seen_t=3.05,
        last_seen_t=3.95,
        prev_diff_t=2.9,
        next_diff_t=4.1,
        abut_prev=False,
        abut_next=False,
        frame_indices=[1],
        timestamps=[3.5],
        band_boxes_per_frame=[{}],
        band_polarities={0: "light"},
        interior_timestamps=[3.5],
    )
    alv0 = AlignedLineViews(
        line_box=ConsensusLineBox(band_idx=0, line_order=0, x1=10, y1=10, x2=250, y2=58),
        views=[np.full((48, 240, 3), 128, dtype=np.uint8) for _ in range(2)],
        weights=[0.5, 0.5],
        has_cleaned_view=False,
    )
    alv1 = AlignedLineViews(
        line_box=ConsensusLineBox(band_idx=0, line_order=0, x1=10, y1=10, x2=130, y2=58),
        views=[np.full((48, 120, 3), 128, dtype=np.uint8)],
        weights=[1.0],
        has_cleaned_view=False,
    )

    spy = _SpyPhaseEngine()
    pipe = SubtitleOcrPipeline(ocr_engine=spy, ffmpeg_path=Path("/usr/bin/true"))  # type: ignore[arg-type]
    meta = VideoMeta(path=Path("phase_test.mp4"), width=rw, height=rh, fps=25.0, duration_sec=10.0)
    updates = []
    entries = readout.read_events(pipe.ocr_engine,
        meta=meta,
        events_by_role={RoiRole.MAIN: [ev0, ev1]},
        line_views_by_role={RoiRole.MAIN: {0: [alv0], 1: [alv1]}},
        ambiguous_boundaries=[],
        settings=OcrSettings(min_confidence=0.80, filter_background_text=False),
        cancel_event=None,
        on_progress=lambda p, m: updates.append((p, m)),
    )

    assert [e.text for e in entries] == ["I'll", "A"]
    assert [p for p, _ in updates] == sorted(p for p, _ in updates)
    messages = [m for _, m in updates]
    retry = messages.index("阶段 3/3：复核疑难文字与标点")
    assert messages[retry - 1] == messages[retry + 1] == "阶段 3/3：多帧融合识别字幕文字（2/3 张图像）"
    assert "阶段 3/3：多帧融合识别字幕文字（3/3 张图像）" in messages
    assert spy.calls == [
        (320, [240, 240]),
        (320, [244, 244]),
        (192, [120]),
    ]
    assert len(alv0.views) == 0 and len(alv1.views) == 0


def test_build_stage2_interior_targets_densifies_short_events_and_skips_dropout_gaps() -> None:
    from subtitle_ocr.core.event_windows import _build_stage2_interior_targets
    from subtitle_ocr.core.visual_tracker import VisualSubtitleEvent

    def _mk_ev(ts: list[float], interior: list[float]) -> VisualSubtitleEvent:
        return VisualSubtitleEvent(
            role=RoiRole.MAIN,
            event_idx=0,
            start_sec=ts[0] - 0.1,
            end_sec=ts[-1] + 0.1,
            first_seen_t=ts[0],
            last_seen_t=ts[-1],
            prev_diff_t=ts[0] - 0.2,
            next_diff_t=ts[-1] + 0.2,
            abut_prev=False,
            abut_next=False,
            frame_indices=list(range(len(ts))),
            timestamps=ts,
            band_boxes_per_frame=[{} for _ in ts],
            band_polarities={0: "light"},
            interior_timestamps=interior,
        )

    # 1) 4-frame contiguous cue (~0.8s @ 5fps) densifies from 2 interior frames to 5
    ev4 = _mk_ev([800.4, 800.6, 800.8, 801.0], [800.6, 800.8])
    t4 = _build_stage2_interior_targets(ev4, step_sec=0.2)
    assert len(t4) == 5
    assert t4[0] >= 800.46 and t4[-1] <= 800.94

    # 2) 3-frame contiguous cue (~0.6s @ 5fps) densifies from 1 interior frame to 4
    ev3 = _mk_ev([10.0, 10.2, 10.4], [10.2])
    t3 = _build_stage2_interior_targets(ev3, step_sec=0.2)
    assert len(t3) == 4
    assert t3[0] >= 10.06 and t3[-1] <= 10.34

    # 3) Bridged dropout cue ([0.0, 0.2] + gap + [0.6, 0.8]) never samples inside bridged gap
    ev_gap = _mk_ev([0.0, 0.2, 0.6, 0.8], [0.2, 0.6])
    t_gap = _build_stage2_interior_targets(ev_gap, step_sec=0.2)
    assert len(t_gap) >= 3
    assert all(not (0.2001 < t < 0.5999) for t in t_gap)

    # 4) Ultra-brief 2-frame cue stays untouched at 2 targets
    ev2 = _mk_ev([319.1, 319.3], [319.1, 319.3])
    assert _build_stage2_interior_targets(ev2, step_sec=0.2) == [319.1, 319.3]

    # 5) At 10 fps (step_sec=0.1), a 0.5s (6-frame) cue keeps its 4 real interior frames
    ev_10_6 = _mk_ev(
        [100.0, 100.1, 100.2, 100.3, 100.4, 100.5],
        [100.1, 100.2, 100.3, 100.4],
    )
    assert _build_stage2_interior_targets(ev_10_6, step_sec=0.1) == [
        100.1,
        100.2,
        100.3,
        100.4,
    ]

    # 6) At 10 fps, a 0.4s (5-frame) cue keeps its 3 real interior frames safely;
    #    a 0.3s (4-frame) cue densifies from 2 to 3 frames within >=0.06s edge margin.
    ev_10_5 = _mk_ev([200.0, 200.1, 200.2, 200.3, 200.4], [200.1, 200.2, 200.3])
    assert _build_stage2_interior_targets(ev_10_5, step_sec=0.1) == [200.1, 200.2, 200.3]

    ev_10_4 = _mk_ev([300.0, 300.1, 300.2, 300.3], [300.1, 300.2])
    t_10_4 = _build_stage2_interior_targets(ev_10_4, step_sec=0.1)
    assert len(t_10_4) == 3
    assert t_10_4[0] >= 300.06 and t_10_4[-1] <= 300.24


def test_stage2_drops_vertically_scrolling_event_and_respects_filter_flag(monkeypatch) -> None:
    import cv2

    from subtitle_ocr.core.measurements import BoxVisualStats, build_det_box
    from subtitle_ocr.core.visual_tracker import VisualSubtitleEvent
    from subtitle_ocr.models import VideoMeta

    rw, rh = 1000, 120
    vis = BoxVisualStats(
        p95=240.0,
        p05=18.0,
        p50=30.0,
        contrast=222.0,
        grad95=520.0,
        light_fg_bgr=np.array([240.0, 240.0, 240.0], dtype=np.float32),
        dark_fg_bgr=np.array([18.0, 18.0, 18.0], dtype=np.float32),
        pixel_samples=np.zeros((4, 3), dtype=np.uint8),
        v_p95=240.0,
        outline_score=0.7,
        edge_hash=1,
    )
    box_real = build_det_box(
        np.array([[300, 28], [680, 28], [680, 96], [300, 96]], dtype=np.float32),
        rw,
        rh,
        vis,
    )
    box_scroll = build_det_box(
        np.array([[310, 32], [670, 32], [670, 96], [310, 96]], dtype=np.float32),
        rw,
        rh,
        vis,
    )
    assert box_real is not None and box_scroll is not None

    blank_frame = np.full((rh, rw, 3), 18, dtype=np.uint8)
    real_frame = blank_frame.copy()
    cv2.putText(real_frame, "HELLO REAL", (315, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (0, 0, 0), 5)
    cv2.putText(real_frame, "HELLO REAL", (315, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (240, 240, 240), 2)

    def _render_at(t: float) -> np.ndarray:
        if 0.96 <= t < 1.92:
            return real_frame
        if 1.94 <= t <= 2.32:
            im = blank_frame.copy()
            y_pos = int(round(136.0 - 350.0 * (t - 1.94)))
            cv2.putText(im, "CREDIT NAME", (320, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (0, 0, 0), 5)
            cv2.putText(im, "CREDIT NAME", (320, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (240, 240, 240), 2)
            return im
        return blank_frame

    def _fake_extract_window(**kwargs):
        s = float(kwargs["start_sec"])
        e = float(kwargs["end_sec"])
        out: list[tuple[float, np.ndarray]] = []
        t = s
        while t <= e + 1e-6:
            out.append((round(t, 4), _render_at(t)))
            t += 0.04
        return out

    monkeypatch.setattr(event_windows, "extract_window_frames", _fake_extract_window)

    def _make_events() -> list[VisualSubtitleEvent]:
        return [
            VisualSubtitleEvent(
                role=RoiRole.MAIN,
                event_idx=0,
                start_sec=0.90,
                end_sec=1.95,
                first_seen_t=1.0,
                last_seen_t=1.8,
                prev_diff_t=0.8,
                next_diff_t=2.1,
                abut_prev=False,
                abut_next=True,
                frame_indices=[5, 6, 7, 8, 9],
                timestamps=[1.0, 1.2, 1.4, 1.6, 1.8],
                band_boxes_per_frame=[{0: [box_real]} for _ in range(5)],
                band_polarities={0: "light"},
                interior_timestamps=[1.2, 1.4, 1.6],
            ),
            VisualSubtitleEvent(
                role=RoiRole.MAIN,
                event_idx=1,
                start_sec=1.95,
                end_sec=2.30,
                first_seen_t=2.1,
                last_seen_t=2.1,
                prev_diff_t=1.8,
                next_diff_t=2.3,
                abut_prev=True,
                abut_next=False,
                frame_indices=[10],
                timestamps=[2.1],
                band_boxes_per_frame=[{0: [box_scroll]}],
                band_polarities={0: "light"},
                interior_timestamps=[2.1],
            ),
        ]

    meta = VideoMeta(path=Path("scroll.mp4"), width=rw, height=rh, fps=25.0, duration_sec=4.0)

    # 1) filter_background_text=True, enable_boundary_refine=True
    evs_ref = _make_events()
    lv_ref, amb_ref = event_windows.measure_events(Path("/usr/bin/true"),
        video_path=Path("scroll.mp4"),
        meta=meta,
        pixel_rects={RoiRole.MAIN: (0, 0, rw, rh)},
        events_by_role={RoiRole.MAIN: evs_ref},
        settings=OcrSettings(sample_fps=5.0, filter_background_text=True, enable_boundary_refine=True),
        safe_start=0.0,
        safe_end=4.0,
        hdr_lut=None,
        cancel_event=None,
        on_progress=None,
    )
    assert len(lv_ref[RoiRole.MAIN][0]) >= 1 and lv_ref[RoiRole.MAIN][0][0].views
    assert lv_ref[RoiRole.MAIN][1] == []
    assert all(not (a.mode == "switch" and a.right_idx == 1) for a in amb_ref)
    assert evs_ref[0].end_sec <= 2.05

    # 2) filter_background_text=True, enable_boundary_refine=False
    lv_noref, _ = event_windows.measure_events(Path("/usr/bin/true"),
        video_path=Path("scroll.mp4"),
        meta=meta,
        pixel_rects={RoiRole.MAIN: (0, 0, rw, rh)},
        events_by_role={RoiRole.MAIN: _make_events()},
        settings=OcrSettings(sample_fps=5.0, filter_background_text=True, enable_boundary_refine=False),
        safe_start=0.0,
        safe_end=4.0,
        hdr_lut=None,
        cancel_event=None,
        on_progress=None,
    )
    assert len(lv_noref[RoiRole.MAIN][0]) >= 1 and lv_noref[RoiRole.MAIN][0][0].views
    assert lv_noref[RoiRole.MAIN][1] == []

    # 3) filter_background_text=False preserves both
    lv_off, _ = event_windows.measure_events(Path("/usr/bin/true"),
        video_path=Path("scroll.mp4"),
        meta=meta,
        pixel_rects={RoiRole.MAIN: (0, 0, rw, rh)},
        events_by_role={RoiRole.MAIN: _make_events()},
        settings=OcrSettings(sample_fps=5.0, filter_background_text=False, enable_boundary_refine=True),
        safe_start=0.0,
        safe_end=4.0,
        hdr_lut=None,
        cancel_event=None,
        on_progress=None,
    )
    assert len(lv_off[RoiRole.MAIN][0]) >= 1 and lv_off[RoiRole.MAIN][0][0].views
    assert len(lv_off[RoiRole.MAIN][1]) >= 1 and lv_off[RoiRole.MAIN][1][0].views


def test_stage2_10fps_tighter_boundary_windows_and_stationary_scroll_probe_gating() -> None:
    from subtitle_ocr.core.measurements import BoxVisualStats, build_det_box
    from subtitle_ocr.core.event_windows import _needs_stage2_scroll_probe
    from subtitle_ocr.core.visual_tracker import VisualSubtitleEvent
    from subtitle_ocr.models import VideoMeta

    rw, rh = 1000, 120
    vis = BoxVisualStats(
        p95=240.0,
        p05=18.0,
        p50=30.0,
        contrast=222.0,
        grad95=520.0,
        light_fg_bgr=np.array([240.0, 240.0, 240.0], dtype=np.float32),
        dark_fg_bgr=np.array([18.0, 18.0, 18.0], dtype=np.float32),
        pixel_samples=np.zeros((4, 3), dtype=np.uint8),
        v_p95=240.0,
        outline_score=0.7,
        edge_hash=1,
    )

    def _box_at_y(y1_px: float, y2_px: float):
        b = build_det_box(
            np.array([[300, y1_px], [680, y1_px], [680, y2_px], [300, y2_px]], dtype=np.float32),
            rw,
            rh,
            vis,
        )
        assert b is not None
        return b

    stat_box = _box_at_y(30.0, 90.0)
    stat_ev = VisualSubtitleEvent(
        role=RoiRole.MAIN,
        event_idx=0,
        start_sec=9.95,
        end_sec=10.55,
        first_seen_t=10.0,
        last_seen_t=10.5,
        prev_diff_t=9.9,
        next_diff_t=10.6,
        abut_prev=False,
        abut_next=False,
        frame_indices=[0, 1, 2, 3, 4, 5],
        timestamps=[10.0, 10.1, 10.2, 10.3, 10.4, 10.5],
        band_boxes_per_frame=[{0: [stat_box]} for _ in range(6)],
        band_polarities={0: "light"},
        interior_timestamps=[10.1, 10.2, 10.3, 10.4],
    )
    short_ev = VisualSubtitleEvent(
        role=RoiRole.MAIN,
        event_idx=1,
        start_sec=12.95,
        end_sec=13.15,
        first_seen_t=13.0,
        last_seen_t=13.1,
        prev_diff_t=12.9,
        next_diff_t=13.2,
        abut_prev=False,
        abut_next=False,
        frame_indices=[30, 31],
        timestamps=[13.0, 13.1],
        band_boxes_per_frame=[{0: [stat_box]}, {0: [stat_box]}],
        band_polarities={0: "light"},
        interior_timestamps=[13.0, 13.1],
    )
    drift_ev = VisualSubtitleEvent(
        role=RoiRole.MAIN,
        event_idx=2,
        start_sec=15.95,
        end_sec=16.45,
        first_seen_t=16.0,
        last_seen_t=16.4,
        prev_diff_t=15.9,
        next_diff_t=16.5,
        abut_prev=False,
        abut_next=False,
        frame_indices=[60, 61, 62, 63, 64],
        timestamps=[16.0, 16.1, 16.2, 16.3, 16.4],
        band_boxes_per_frame=[{0: [_box_at_y(24.0 + 4.0 * i, 74.0 + 4.0 * i)]} for i in range(5)],
        band_polarities={0: "light"},
        interior_timestamps=[16.1, 16.2, 16.3],
    )

    assert _needs_stage2_scroll_probe(stat_ev) is False
    assert _needs_stage2_scroll_probe(short_ev) is True
    assert _needs_stage2_scroll_probe(drift_ev) is True

    meta = VideoMeta(path=Path("dummy.mp4"), width=rw, height=rh, fps=25.0, duration_sec=30.0)

    ev_5 = VisualSubtitleEvent(
        role=RoiRole.MAIN,
        event_idx=0,
        start_sec=9.9,
        end_sec=10.5,
        first_seen_t=10.0,
        last_seen_t=10.4,
        prev_diff_t=9.8,
        next_diff_t=10.6,
        abut_prev=False,
        abut_next=False,
        frame_indices=[0, 1, 2],
        timestamps=[10.0, 10.2, 10.4],
        band_boxes_per_frame=[{0: [stat_box]} for _ in range(3)],
        band_polarities={0: "light"},
        interior_timestamps=[10.2],
    )
    chunks_5, _, _ = event_windows.plan_windows(
        meta=meta,
        crop_rect=(0, 0, rw, rh),
        events=[ev_5],
        settings=OcrSettings(sample_fps=5.0, filter_background_text=True, enable_boundary_refine=True),
        safe_start=0.0,
        safe_end=30.0,
    )
    chunks_10, _, _ = event_windows.plan_windows(
        meta=meta,
        crop_rect=(0, 0, rw, rh),
        events=[stat_ev, short_ev, drift_ev],
        settings=OcrSettings(sample_fps=10.0, filter_background_text=True, enable_boundary_refine=True),
        safe_start=0.0,
        safe_end=30.0,
    )
    bts_5 = [bt for ch in chunks_5 for bt in ch.boundary_tasks]
    bts_10 = [bt for ch in chunks_10 for bt in ch.boundary_tasks if bt.right_idx == 0 or bt.left_idx == 0]
    w5 = [round(bt.win_end - bt.win_start, 3) for bt in bts_5]
    w10 = [round(bt.win_end - bt.win_start, 3) for bt in bts_10]
    assert len(w5) == 2 and all(w >= 0.50 for w in w5)
    assert len(w10) == 2 and all(w <= 0.34 for w in w10)

    probe_evs = {ev_idx for ch in chunks_10 for ev_idx, _ in ch.scroll_probes}
    assert probe_evs == {1, 2}
