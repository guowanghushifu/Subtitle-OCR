"""End-to-end 2-stage pipeline test on a generated 1280x720 bilingual video."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from subtitle_ocr.core.ffmpeg import find_ffmpeg
from subtitle_ocr.core.ocr_engine import OcrEngine
from subtitle_ocr.core.pipeline import SubtitleOcrPipeline, _compute_tile_diff, _prepare_gray
from subtitle_ocr.core.srt import entries_to_srt, write_srt
from subtitle_ocr.core.text_merger import text_similarity
from subtitle_ocr.models import NormalizedRect, OcrSettings, RoiRole

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_sample_video import GROUND_TRUTH_MAIN, GROUND_TRUTH_TOP, generate_sample_video  # noqa: E402


def test_full_two_stage_pipeline_bilingual_and_top_note(tmp_path: Path) -> None:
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
    assert any(m.startswith("阶段1/2：识别字幕内容") for m in progress_msgs)
    assert any(m.startswith("阶段2/2：校准字幕时间轴") for m in progress_msgs)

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


def test_pipeline_discards_results_below_confidence_threshold(tmp_path: Path) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    mp4_path = tmp_path / "low_conf.mp4"
    subprocess.run(
        [
            str(ff),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=10:d=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        check=True,
    )

    class _LowConfEngine:
        def recognize(self, image_bgr, min_confidence: float = 0.60):  # noqa: ANN001, ANN202
            del image_bgr
            score = 0.55
            if score < min_confidence:
                return "", 0.0
            return "低置信度文本", score

    pipeline = SubtitleOcrPipeline(ocr_engine=_LowConfEngine(), ffmpeg_path=ff)  # type: ignore[arg-type]
    live_seen = []
    entries = pipeline.run(
        video_path=mp4_path,
        rois={RoiRole.MAIN: NormalizedRect(0.1, 0.7, 0.8, 0.2)},
        settings=OcrSettings(sample_fps=3.0, min_confidence=0.70, enable_boundary_refine=False),
        on_live_entry=lambda entry: live_seen.append(entry),
    )
    assert entries == []
    assert live_seen == []


def test_tile_diff_detects_short_two_char_subtitle_in_wide_roi() -> None:
    font_path = "/System/Library/Fonts/STHeiti Medium.ttc"
    font = (
        ImageFont.truetype(font_path, 38)
        if Path(font_path).exists()
        else ImageFont.load_default()
    )
    blank = Image.new("RGB", (1024, 160), color=(22, 26, 34))
    short = blank.copy()
    draw = ImageDraw.Draw(short)
    draw.text(
        (470, 56),
        "好的",
        font=font,
        fill=(255, 255, 255),
        stroke_width=2,
        stroke_fill=(0, 0, 0),
    )
    g0 = _prepare_gray(np.asarray(blank)[:, :, ::-1].copy())
    g1 = _prepare_gray(np.asarray(short)[:, :, ::-1].copy())
    tile_diff = _compute_tile_diff(g0, g1)
    assert tile_diff > OcrSettings().static_diff_threshold * 2.0


def test_stage2_coalesced_batched_boundary_refinement_accuracy(tmp_path: Path) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    cues = [
        (0.50, 1.40, "你好 世界"),
        (1.60, 1.95, "好的"),
        (2.40, 3.80, "今天天气真好 我们去公园吧"),
    ]
    font_path = "/System/Library/Fonts/STHeiti Medium.ttc"
    font = (
        ImageFont.truetype(font_path, 42)
        if Path(font_path).exists()
        else ImageFont.load_default()
    )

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

    font_path = "/System/Library/Fonts/STHeiti Medium.ttc"
    main_font = (
        ImageFont.truetype(font_path, 40)
        if Path(font_path).exists()
        else ImageFont.load_default()
    )
    sign_font = (
        ImageFont.truetype(font_path, 22)
        if Path(font_path).exists()
        else ImageFont.load_default()
    )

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
    live_out = []
    live_text = {RoiRole.MAIN: "你敢"}
    live_start = {RoiRole.MAIN: 100.2}
    live_conf = {RoiRole.MAIN: [1.0]}
    pipeline._update_live_stream(
        role=RoiRole.MAIN,
        ts=100.9,  # half_step at 5fps = 0.1 -> end_t = 100.8
        text="",
        conf=0.0,
        settings=OcrSettings(sample_fps=5.0, min_duration_sec=0.6),
        live_active_text=live_text,
        live_active_start=live_start,
        live_active_conf=live_conf,
        on_live_entry=live_out.append,
    )
    assert len(live_out) == 1
    assert live_out[0].text == "你敢"


def test_pipeline_bilingual_white_cn_yellow_en_filters_background_signs(tmp_path: Path) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    font_path = "/System/Library/Fonts/STHeiti Medium.ttc"
    cn_font = (
        ImageFont.truetype(font_path, 36)
        if Path(font_path).exists()
        else ImageFont.load_default()
    )
    en_font = (
        ImageFont.truetype(font_path, 26)
        if Path(font_path).exists()
        else ImageFont.load_default()
    )
    sign_font = (
        ImageFont.truetype(font_path, 22)
        if Path(font_path).exists()
        else ImageFont.load_default()
    )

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
    for fi in range(int(total_sec * fps)):
        t = fi / float(fps)
        img = Image.new("RGB", (width, height), color=(24, 30, 40))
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
) -> None:
    import subprocess

    ff = find_ffmpeg()
    assert ff is not None

    mp4_path = tmp_path / "bilingual_tail_dropout.mp4"
    width, height, fps, total_sec = 320, 180, 25, 2.4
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
        if 0.40 <= t < 1.20:
            val = 120
        elif 1.20 <= t < 1.60:
            val = 220
        else:
            val = 20
        frame = np.full((height, width, 3), val, dtype=np.uint8)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    class _TailDropoutEngine:
        def recognize(self, image_bgr: np.ndarray, min_confidence: float = 0.95) -> tuple[str, float]:
            del min_confidence
            mean_val = float(np.mean(image_bgr))
            if mean_val < 70.0:
                return "", 0.0
            if mean_val < 170.0:
                return "不是这个词\nThat's not the line.", 0.99
            return "不是这个词", 0.99

    pipeline = SubtitleOcrPipeline(ocr_engine=_TailDropoutEngine(), ffmpeg_path=ff)  # type: ignore[arg-type]
    live_entries = []
    entries = pipeline.run(
        video_path=mp4_path,
        rois={RoiRole.MAIN: NormalizedRect(0.10, 0.70, 0.80, 0.25)},
        settings=OcrSettings(
            sample_fps=5.0,
            enable_boundary_refine=True,
            min_confidence=0.95,
            similarity_threshold=0.90,
            min_duration_sec=0.20,
        ),
        on_live_entry=live_entries.append,
    )

    assert len(entries) == 1, f"Expected single merged entry, got: {entries}"
    assert entries[0].text == "不是这个词\nThat's not the line."
    assert abs(entries[0].start_sec - 0.40) <= 0.08
    assert abs(entries[0].end_sec - 1.60) <= 0.08

    assert len(live_entries) == 1
    assert live_entries[0].text == "不是这个词\nThat's not the line."
