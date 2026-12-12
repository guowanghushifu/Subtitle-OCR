#!/usr/bin/env python3
"""Generate macOS (.icns, .png) and Windows (.ico) icons from full-bleed artwork."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "assets" / "icons" / "icon_artwork.png"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "assets" / "icons"
DEFAULT_NAME = "SubtitleOCR"

ICONSET_SPECS: tuple[tuple[str, int], ...] = (
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
)

WINDOWS_ICO_SIZES: list[tuple[int, int]] = [
    (16, 16),
    (24, 24),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
]


def _render_squircle_icon(
    artwork: Image.Image,
    *,
    canvas_size: int,
    body_size: int,
    shadow_offset_y: int,
    shadow_blur_radius: float,
    shadow_opacity: float,
) -> Image.Image:
    """Apply Apple continuous squircle (Lamé p=5) mask, glass rim highlight, and drop shadow."""
    ss = 2
    hi_canvas = canvas_size * ss
    hi_body = body_size * ss
    margin = (hi_canvas - hi_body) // 2

    fitted_rgb = np.asarray(
        ImageOps.fit(artwork.convert("RGB"), (hi_body, hi_body), method=Image.Resampling.LANCZOS),
        dtype=np.float64,
    )
    # Pad RGB by clamping edge pixels so LANCZOS downsampling never pulls black from transparent outside.
    pad_after = hi_canvas - hi_body - margin
    canvas_rgb = np.pad(
        fitted_rgb,
        ((margin, pad_after), (margin, pad_after), (0, 0)),
        mode="edge",
    )

    half = hi_canvas / 2.0
    a = hi_body / 2.0
    yy, xx = np.mgrid[0:hi_canvas, 0:hi_canvas].astype(np.float64)
    dx = np.abs((xx + 0.5) - half) / a
    dy = np.abs((yy + 0.5) - half) / a
    r = np.power(np.power(dx, 5.0) + np.power(dy, 5.0), 0.2)
    dist_px = (1.0 - r) * a
    alpha = np.clip(dist_px + 0.5, 0.0, 1.0)

    # Subtle top-weighted inner glass rim highlight along 0.0 <= dist_px <= 3.5 (at 2x scale).
    in_rim = (dist_px >= 0.0) & (dist_px <= 3.5)
    rim_profile = np.where(in_rim, np.sin(np.clip(dist_px / 3.5, 0.0, 1.0) * np.pi), 0.0)
    y_norm = np.clip(((yy + 0.5) - margin) / float(hi_body), 0.0, 1.0)
    rim_strength = 0.22 * np.power(1.0 - 0.78 * y_norm, 1.4)
    rim_blend = (rim_profile * rim_strength)[..., None]
    canvas_rgb = canvas_rgb * (1.0 - rim_blend) + 255.0 * rim_blend

    hi_rgba = np.empty((hi_canvas, hi_canvas, 4), dtype=np.uint8)
    hi_rgba[..., :3] = np.clip(np.rint(canvas_rgb), 0, 255).astype(np.uint8)
    hi_rgba[..., 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)

    squircle = Image.fromarray(hi_rgba, mode="RGBA").resize(
        (canvas_size, canvas_size),
        resample=Image.Resampling.LANCZOS,
    )

    if shadow_opacity <= 0.0:
        return squircle

    alpha_channel = squircle.getchannel("A")
    shifted_alpha = Image.new("L", (canvas_size, canvas_size), 0)
    shifted_alpha.paste(alpha_channel, (0, shadow_offset_y))
    blurred_alpha = shifted_alpha.filter(ImageFilter.GaussianBlur(radius=shadow_blur_radius))

    shadow_alpha_arr = np.asarray(blurred_alpha, dtype=np.float64) * shadow_opacity
    shadow_rgba = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    shadow_rgba[..., 3] = np.clip(np.rint(shadow_alpha_arr), 0, 255).astype(np.uint8)
    shadow_canvas = Image.fromarray(shadow_rgba, mode="RGBA")
    return Image.alpha_composite(shadow_canvas, squircle)


def build_macos_master(artwork: Image.Image) -> Image.Image:
    """Create 1024x1024 Apple HIG squircle icon with 824x824 body and soft shadow."""
    return _render_squircle_icon(
        artwork,
        canvas_size=1024,
        body_size=824,
        shadow_offset_y=12,
        shadow_blur_radius=16.0,
        shadow_opacity=0.28,
    )


def build_windows_master(artwork: Image.Image) -> Image.Image:
    """Create tighter-padded 512x512 squircle variant (~92% fill) for Windows .ico."""
    return _render_squircle_icon(
        artwork,
        canvas_size=512,
        body_size=472,
        shadow_offset_y=4,
        shadow_blur_radius=6.0,
        shadow_opacity=0.18,
    )


def build_icns(master_1024: Image.Image, output_icns: Path) -> None:
    """Populate a temporary .iconset folder and compile .icns with macOS iconutil."""
    iconutil_bin = shutil.which("iconutil") or "/usr/bin/iconutil"
    if not Path(iconutil_bin).exists():
        raise RuntimeError("macOS iconutil tool not found; cannot build .icns")

    with tempfile.TemporaryDirectory(prefix="subtitleocr_iconset_") as tmp_dir:
        iconset_dir = Path(tmp_dir) / f"{output_icns.stem}.iconset"
        iconset_dir.mkdir(parents=True, exist_ok=True)
        for filename, size in ICONSET_SPECS:
            resized = (
                master_1024
                if size == 1024
                else master_1024.resize((size, size), resample=Image.Resampling.LANCZOS)
            )
            resized.save(iconset_dir / filename, format="PNG")

        subprocess.run(
            [iconutil_bin, "-c", "icns", str(iconset_dir), "-o", str(output_icns)],
            check=True,
        )


def build_preview_sheet(master_1024: Image.Image, preview_path: Path) -> None:
    """Render a multi-size light/dark contact sheet for visual verification."""
    sizes = (256, 128, 64, 32, 16)
    pad_x = 32
    gap_x = 28
    row_height = 330
    label_area_w = 180
    total_w = label_area_w + sum(sizes) + gap_x * (len(sizes) - 1) + pad_x * 2
    total_h = row_height * 2

    sheet = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 255))
    draw = ImageDraw.Draw(sheet)

    rows = (
        ("Light Finder\n#F3F4F6", (243, 244, 246, 255), (17, 24, 39, 255)),
        ("Dark Dock\n#16181D", (22, 24, 29, 255), (229, 231, 235, 255)),
    )

    for row_idx, (row_title, bg_color, fg_color) in enumerate(rows):
        y0 = row_idx * row_height
        y1 = y0 + row_height
        draw.rectangle((0, y0, total_w, y1), fill=bg_color)
        draw.text((pad_x, y0 + row_height // 2 - 14), row_title, fill=fg_color)

        cur_x = label_area_w
        baseline_y = y0 + 275
        for sz in sizes:
            icon_resized = master_1024.resize((sz, sz), resample=Image.Resampling.LANCZOS)
            paste_y = baseline_y - sz - 12
            sheet.alpha_composite(icon_resized, (cur_x, paste_y))
            draw.text((cur_x, baseline_y), f"{sz}px", fill=fg_color)
            cur_x += sz + gap_x

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(preview_path, format="PNG")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Full-bleed master artwork image (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination directory for generated icons (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_NAME,
        help=f"Base filename for generated icons (default: {DEFAULT_NAME})",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=None,
        help="Optional output path for a multi-size light/dark contact sheet PNG",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Master icon artwork not found: {input_path}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(input_path) as raw:
        artwork = raw.convert("RGBA")

    master_1024 = build_macos_master(artwork)
    png_path = output_dir / f"{args.name}.png"
    master_1024.save(png_path, format="PNG")

    icns_path = output_dir / f"{args.name}.icns"
    build_icns(master_1024, icns_path)

    win_master = build_windows_master(artwork)
    ico_path = output_dir / f"{args.name}.ico"
    win_master.save(ico_path, format="ICO", sizes=WINDOWS_ICO_SIZES)

    if args.preview is not None:
        build_preview_sheet(master_1024, args.preview.resolve())

    print(f"[OK] Generated icons in {output_dir}:")
    print(f"  - {png_path.name} ({png_path.stat().st_size} bytes)")
    print(f"  - {icns_path.name} ({icns_path.stat().st_size} bytes)")
    print(f"  - {ico_path.name} ({ico_path.stat().st_size} bytes)")
    if args.preview is not None:
        print(f"  - preview: {args.preview.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
