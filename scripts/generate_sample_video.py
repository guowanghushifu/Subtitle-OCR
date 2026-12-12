#!/usr/bin/env python3
"""Generate a realistic 1280x720 25fps test MP4 with CN/EN main subtitles and top annotation."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def find_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str in FONT_CANDIDATES:
        p = Path(path_str)
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


GROUND_TRUTH_MAIN = [
    (1.00, 3.20, "你好世界 Hello World"),
    (3.60, 6.00, "字幕识别测试\nSubtitle OCR Test"),
    (6.80, 9.00, "精准时间轴 50ms"),
]

GROUND_TRUTH_TOP = [
    (2.00, 5.00, "顶部注释 Top Note"),
]


def _draw_centered_multiline(
    draw: ImageDraw.ImageDraw,
    text: str,
    center_x: int,
    top_y: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int] = (255, 255, 255),
) -> None:
    lines = text.split("\n")
    y = top_y
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, stroke_width=3)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x = center_x - tw // 2
        draw.text(
            (x, y),
            line,
            font=font,
            fill=fill,
            stroke_width=3,
            stroke_fill=(0, 0, 0),
        )
        y += th + 12


def generate_sample_video(
    output_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    width: int = 1280,
    height: int = 720,
    fps: int = 25,
    duration_sec: float = 10.0,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    main_font = find_cjk_font(40)
    top_font = find_cjk_font(34)

    total_frames = int(round(duration_sec * fps))
    # Base RGB background template (smooth gradient)
    xs = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, height, dtype=np.float32)[:, None]

    cmd = [
        ffmpeg_bin,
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
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=44100:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for idx in range(total_frames):
            t = idx / float(fps)
            # Animated moving background across the frame (calm enough in subtitle bands, dynamic overall)
            phase = (t / duration_sec) * 2.0 * np.pi
            r = (40 + 45 * np.sin(xs * 3.0 + phase)).clip(0, 255).astype(np.uint8)
            g = (50 + 40 * np.cos(ys * 2.5 - phase)).clip(0, 255).astype(np.uint8)
            b = (85 + 35 * np.sin((xs + ys) * 2.0 + phase)).clip(0, 255).astype(np.uint8)

            frame = np.empty((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = r
            frame[:, :, 1] = g
            frame[:, :, 2] = b

            # Moving vertical accent bar in the middle area (outside subtitle strips)
            bar_x = int(((idx * 7) % (width - 80)) + 20)
            frame[240:480, bar_x : bar_x + 40] = (200, 110, 60)

            pil_img = Image.fromarray(frame, mode="RGB")
            draw = ImageDraw.Draw(pil_img)

            for s, e, txt in GROUND_TRUTH_MAIN:
                if s <= t < e:
                    _draw_centered_multiline(draw, txt, width // 2, 575, main_font)
                    break

            for s, e, txt in GROUND_TRUTH_TOP:
                if s <= t < e:
                    _draw_centered_multiline(
                        draw, txt, width // 2, 42, top_font, fill=(255, 235, 130)
                    )
                    break

            proc.stdin.write(pil_img.tobytes())

        proc.stdin.close()
        rc = proc.wait(timeout=60)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate sample bilingual subtitle MP4.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tests/tmp/sample_bilingual.mp4"),
        help="Output MP4 path",
    )
    args = parser.parse_args()
    out = generate_sample_video(args.output)
    print(f"Generated sample video: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
