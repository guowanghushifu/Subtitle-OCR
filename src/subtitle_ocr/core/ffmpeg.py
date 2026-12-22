"""FFmpeg/FFprobe discovery, video metadata probing, and ROI frame streaming."""

from __future__ import annotations

import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..constants import MACOS_FALLBACK_BIN_DIRS, WINDOWS_FALLBACK_BIN_DIRS
from ..models import RoiRole, VideoMeta
from .win_gpu import GPU_DEVICE_AUTO, get_preferred_windows_gpu, resolve_windows_gpu_order

_HDR_TRANSFERS = frozenset({"smpte2084", "arib-std-b67"})

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_RES_FPS_RE = re.compile(
    r"Video:.*?,\s*(\d{2,5})x(\d{2,5})\b.*?(?:(\d+(?:\.\d+)?)\s*(?:fps|tbr))",
    re.DOTALL,
)
_ROTATE_RE = re.compile(r"(?:rotate\s*:\s*|rotation of\s*)(-?\d+(?:\.\d+)?)", re.IGNORECASE)


def _binary_name(base: str) -> str:
    return f"{base}.exe" if sys.platform == "win32" else base


def _is_executable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if sys.platform == "win32":
        return True
    return os.access(path, os.X_OK)


def _subprocess_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window:
            kwargs["creationflags"] = create_no_window
    return kwargs


def _candidate_app_dirs() -> list[Path]:
    dirs: list[Path] = []
    exe = Path(sys.executable).resolve()
    dirs.append(exe.parent)

    # For frozen macOS .app: <parent>/SubtitleOCR.app/Contents/MacOS/SubtitleOCR
    if getattr(sys, "frozen", False) and sys.platform == "darwin":
        if len(exe.parents) > 3 and exe.parents[2].suffix == ".app":
            dirs.append(exe.parents[3])

    if sys.platform == "win32":
        dirs.append(exe.parent / "bin")
        dirs.append(exe.parent / "ffmpeg")

    dirs.append(Path.cwd())

    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique


def _windows_fallback_bin_dirs() -> list[Path]:
    dirs: list[Path] = []
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        dirs.append(Path(local_app_data) / "Microsoft" / "WinGet" / "Links")
    user_profile = os.environ.get("USERPROFILE")
    if user_profile:
        dirs.append(Path(user_profile) / "scoop" / "shims")
        dirs.append(Path(user_profile) / "scoop" / "apps" / "ffmpeg" / "current" / "bin")
    for folder in WINDOWS_FALLBACK_BIN_DIRS:
        dirs.append(Path(folder))
    seen: set[Path] = set()
    unique: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique


def find_ffmpeg(custom_path: str | None = None) -> Path | None:
    """Locate ffmpeg executable using explicit order:
    1) User custom path
    2) Application directory (including parent directory of .app on macOS) & cwd
    3) System PATH
    4) Platform fallback directories (macOS Homebrew / Windows WinGet, Scoop, C:\\ffmpeg\\bin)
    """
    bin_name = _binary_name("ffmpeg")

    if custom_path and custom_path.strip():
        candidate = Path(custom_path.strip()).expanduser()
        if candidate.is_dir():
            candidate = candidate / bin_name
        if _is_executable_file(candidate):
            return candidate.resolve()

    for app_dir in _candidate_app_dirs():
        candidate = app_dir / bin_name
        if _is_executable_file(candidate):
            return candidate.resolve()

    which_hit = shutil.which("ffmpeg")
    if which_hit:
        hit_path = Path(which_hit)
        if _is_executable_file(hit_path):
            return hit_path.resolve()

    if sys.platform == "darwin":
        for folder in MACOS_FALLBACK_BIN_DIRS:
            candidate = Path(folder) / bin_name
            if _is_executable_file(candidate):
                return candidate.resolve()
    elif sys.platform == "win32":
        for folder in _windows_fallback_bin_dirs():
            candidate = folder / bin_name
            if _is_executable_file(candidate):
                return candidate.resolve()

    return None


def find_ffprobe(ffmpeg_path: Path | None = None) -> Path | None:
    """Locate ffprobe alongside ffmpeg first, then PATH / platform fallbacks."""
    bin_name = _binary_name("ffprobe")

    if ffmpeg_path is not None:
        sibling = ffmpeg_path.parent / bin_name
        if _is_executable_file(sibling):
            return sibling.resolve()

    for app_dir in _candidate_app_dirs():
        candidate = app_dir / bin_name
        if _is_executable_file(candidate):
            return candidate.resolve()

    which_hit = shutil.which("ffprobe")
    if which_hit:
        hit_path = Path(which_hit)
        if _is_executable_file(hit_path):
            return hit_path.resolve()

    if sys.platform == "darwin":
        for folder in MACOS_FALLBACK_BIN_DIRS:
            candidate = Path(folder) / bin_name
            if _is_executable_file(candidate):
                return candidate.resolve()
    elif sys.platform == "win32":
        for folder in _windows_fallback_bin_dirs():
            candidate = folder / bin_name
            if _is_executable_file(candidate):
                return candidate.resolve()

    return None


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 0.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            return num / den if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def _probe_with_ffprobe(video_path: Path, ffprobe_path: Path) -> VideoMeta | None:
    cmd = [
        str(ffprobe_path),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,duration,pix_fmt,color_transfer,color_primaries:stream_tags=rotate:stream_side_data=rotation:format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        **_subprocess_kwargs(),
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    if not streams:
        return None
    stream = streams[0]

    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if width <= 0 or height <= 0:
        return None

    # Handle rotation metadata so display dimensions match QMediaPlayer / FFmpeg auto-rotate
    rotation = 0.0
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = float(tags["rotate"])
        except (TypeError, ValueError):
            pass
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rotation = float(sd["rotation"])
                break
            except (TypeError, ValueError):
                pass
    if abs(round(rotation)) % 180 == 90:
        width, height = height, width

    fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(stream.get("r_frame_rate"))
    if fps <= 0.0 or fps > 240.0:
        fps = 25.0

    duration_raw = stream.get("duration") or (data.get("format") or {}).get("duration")
    try:
        duration_sec = float(duration_raw) if duration_raw not in (None, "N/A") else 0.0
    except (TypeError, ValueError):
        duration_sec = 0.0

    pix_fmt_raw = stream.get("pix_fmt")
    pix_fmt = str(pix_fmt_raw).strip() if pix_fmt_raw not in (None, "N/A") else ""
    color_transfer_raw = stream.get("color_transfer")
    color_transfer = (
        str(color_transfer_raw).strip() if color_transfer_raw not in (None, "N/A") else ""
    )
    color_primaries_raw = stream.get("color_primaries")
    color_primaries = (
        str(color_primaries_raw).strip() if color_primaries_raw not in (None, "N/A") else ""
    )
    is_hdr = color_transfer.lower() in _HDR_TRANSFERS

    return VideoMeta(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        duration_sec=max(0.0, duration_sec),
        pix_fmt=pix_fmt,
        color_transfer=color_transfer,
        color_primaries=color_primaries,
        is_hdr=is_hdr,
    )


def _probe_with_ffmpeg_stderr(video_path: Path, ffmpeg_path: Path) -> VideoMeta:
    cmd = [str(ffmpeg_path), "-hide_banner", "-i", str(video_path)]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        **_subprocess_kwargs(),
    )
    text = proc.stderr or ""
    res_match = _RES_FPS_RE.search(text)
    if not res_match:
        raise RuntimeError(f"无法解析视频流信息：{video_path.name}")

    width = int(res_match.group(1))
    height = int(res_match.group(2))
    fps = float(res_match.group(3)) if res_match.group(3) else 25.0
    if fps <= 0.0 or fps > 240.0:
        fps = 25.0

    rot_match = _ROTATE_RE.search(text)
    if rot_match:
        try:
            rot = float(rot_match.group(1))
            if abs(round(rot)) % 180 == 90:
                width, height = height, width
        except ValueError:
            pass

    duration_sec = 0.0
    dur_match = _DURATION_RE.search(text)
    if dur_match:
        h, m, s = int(dur_match.group(1)), int(dur_match.group(2)), float(dur_match.group(3))
        duration_sec = h * 3600 + m * 60 + s

    video_line_match = re.search(r"Video:.*$", text, re.MULTILINE)
    video_line = video_line_match.group(0).lower() if video_line_match else ""
    color_transfer = ""
    if "smpte2084" in video_line:
        color_transfer = "smpte2084"
    elif "arib-std-b67" in video_line:
        color_transfer = "arib-std-b67"
    is_hdr = color_transfer in _HDR_TRANSFERS

    return VideoMeta(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        duration_sec=duration_sec,
        color_transfer=color_transfer,
        is_hdr=is_hdr,
    )


def probe_video(video_path: Path, ffmpeg_path: Path, ffprobe_path: Path | None = None) -> VideoMeta:
    """Probe video resolution (accounting for rotation), FPS, and duration."""
    if not video_path.exists():
        raise FileNotFoundError(f"视频文件不存在：{video_path}")

    probe_bin = ffprobe_path if ffprobe_path is not None else find_ffprobe(ffmpeg_path)
    if probe_bin is not None:
        meta = _probe_with_ffprobe(video_path, probe_bin)
        if meta is not None:
            if meta.duration_sec <= 0.0:
                # Try fallback duration parsing from ffmpeg stderr
                try:
                    fb = _probe_with_ffmpeg_stderr(video_path, ffmpeg_path)
                    if fb.duration_sec > 0.0:
                        meta.duration_sec = fb.duration_sec
                except Exception:
                    pass
            return meta

    return _probe_with_ffmpeg_stderr(video_path, ffmpeg_path)


def _read_exact(pipe: Any, num_bytes: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = num_bytes
    while remaining > 0:
        chunk = pipe.read(remaining)
        if not chunk:
            if not chunks:
                return None
            raise RuntimeError(f"FFmpeg 解码失败，最后一帧缺少 {remaining} 字节")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def _terminate_process(proc: subprocess.Popen[bytes]) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
    except Exception:
        pass
    finally:
        for stream in (proc.stdout, proc.stderr, proc.stdin):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


def build_hdr_to_sdr_lut(
    color_transfer: str,
    ref_white_nits: float = 203.0,
) -> np.ndarray | None:
    """Build a 256-entry uint8 LUT mapping HDR PQ/HLG values to SDR sRGB.

    Returns ``None`` for SDR or unrecognized transfer functions.
    """
    ct = (color_transfer or "").strip().lower()
    if ct not in _HDR_TRANSFERS:
        return None

    ref_white = max(1e-6, float(ref_white_nits))
    v = np.arange(256, dtype=np.float64) / 255.0

    if ct == "smpte2084":
        # SMPTE ST 2084 PQ EOTF -> nits -> gentle highlight rolloff
        m1 = 2610.0 / 16384.0
        m2 = (2523.0 / 4096.0) * 128.0
        c1 = 3424.0 / 4096.0
        c2 = (2413.0 / 4096.0) * 32.0
        c3 = (2392.0 / 4096.0) * 32.0

        vp = np.power(v, 1.0 / m2)
        num = np.maximum(vp - c1, 0.0)
        den = np.maximum(c2 - c3 * vp, 1e-12)
        nits = 10000.0 * np.power(num / den, 1.0 / m1)
        x = nits / ref_white
        y_lin = np.clip(x / (1.0 + 0.15 * x), 0.0, 1.0)
    else:
        # ARIB STD-B67 (HLG) inverse OETF -> normalized gentle highlight rolloff
        a = 0.17883277
        b = 0.28466892
        c = 0.55991073
        e_lin = np.where(
            v <= 0.5,
            (v * v) / 3.0,
            (np.exp((v - c) / a) + b) / 12.0,
        )
        nits = 1000.0 * np.power(np.clip(e_lin, 0.0, 1.0), 1.2)
        x = nits / ref_white
        y_lin = np.clip(x / (1.0 + 0.15 * x), 0.0, 1.0)

    # IEC 61966-2-1 sRGB OETF
    srgb = np.where(
        y_lin <= 0.0031308,
        12.92 * y_lin,
        1.055 * np.power(np.maximum(y_lin, 0.0), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def apply_hdr_lut(image_bgr: np.ndarray, lut: np.ndarray | None) -> np.ndarray:
    """Apply a 256-entry uint8 HDR-to-SDR LUT to a BGR image when ``lut`` is set."""
    if lut is None or image_bgr.size == 0:
        return image_bgr
    return cv2.LUT(image_bgr, lut)


def ocr_decode_options(use_gpu: bool, gpu_device_id: int = GPU_DEVICE_AUTO) -> dict[str, Any]:
    """Only Windows ties FFmpeg decoding to the OCR device selection.

    On macOS the CoreML switch controls inference independently of VideoToolbox.
    """
    if sys.platform != "win32":
        return {}
    if not use_gpu:
        return {"use_hwaccel": False}
    if gpu_device_id >= 0:
        return {"gpu_device_id": gpu_device_id}
    return {}


def _hwaccel_args(use_hwaccel: bool = True, gpu_device_id: int = GPU_DEVICE_AUTO) -> list[str]:
    if not use_hwaccel:
        return []
    if sys.platform == "darwin":
        return ["-hwaccel", "videotoolbox"]
    if sys.platform == "win32":
        if gpu_device_id >= 0:
            return ["-hwaccel", "d3d11va", "-hwaccel_device", str(int(gpu_device_id))]
        preferred = get_preferred_windows_gpu(GPU_DEVICE_AUTO)
        if preferred is not None:
            return ["-hwaccel", "d3d11va", "-hwaccel_device", str(preferred.device_id)]
        return []
    return []


def _hwaccel_attempts(
    use_hwaccel: bool, gpu_device_id: int = GPU_DEVICE_AUTO
) -> list[tuple[bool, list[str] | None]]:
    """Return ordered ``(is_hw, explicit_args_or_None)`` decode attempts ending with software."""
    if not use_hwaccel:
        return [(False, [])]
    if sys.platform == "darwin":
        # Route both attempts through _hwaccel_args so benchmarks see software retries.
        return [(True, None), (False, None)]
    if sys.platform == "win32":
        attempts: list[tuple[bool, list[str] | None]] = []
        seen: set[tuple[str, ...]] = set()

        def _add(flags: list[str]) -> None:
            key = tuple(flags)
            if key not in seen:
                seen.add(key)
                attempts.append((True, flags))

        adapters = resolve_windows_gpu_order(preferred_device_id=gpu_device_id)
        if adapters:
            # Try preferred GPU first (discrete by default, or user-pinned), then secondary GPU
            # (e.g. Intel/AMD iGPU that may support newer codecs like AV1/HEVC 10-bit).
            for adapter in adapters[:2]:
                _add(["-hwaccel", "d3d11va", "-hwaccel_device", str(adapter.device_id)])
            _add(["-hwaccel", "dxva2"])
        elif gpu_device_id >= 0:
            _add(["-hwaccel", "d3d11va", "-hwaccel_device", str(int(gpu_device_id))])
            _add(["-hwaccel", "d3d11va"])
            _add(["-hwaccel", "dxva2"])

        attempts.append((False, []))
        return attempts
    return [(False, [])]


def _effective_windows_max_shards(max_shards: int, gpu_device_id: int = GPU_DEVICE_AUTO) -> int:
    if sys.platform != "win32" or max_shards <= 2:
        return max_shards
    preferred = get_preferred_windows_gpu(gpu_device_id)
    if preferred is not None and preferred.is_discrete and preferred.dedicated_vram_bytes >= 4 * 1024**3:
        return max_shards
    return 2


def _sample_time(start: float, index: int, fps: float) -> float:
    # The odd 10 Hz ticks coincide with the centers of the 5 Hz cells.
    phase = 0.0 if fps in (10.0, 20.0) else 0.5
    return start + (index + phase) / fps


def _sample_filter(fps: float) -> str:
    if fps == 20.0:
        return "fps=20:round=up:start_time=0"
    if fps not in (5.0, 10.0):
        return f"fps={fps:.6g}"
    # round=up picks the last frame at or before a tick. Decimate before
    # color conversion, pipe transport and GPU inference, not after Det.
    grid = "fps=10:round=up:start_time=0"
    return grid if fps == 10.0 else grid + ",select='mod(n,2)',setpts=N/(5*TB)"


def _decoded_frames(
    cmd: list[str],
    frame_bytes: int,
    buffer_size: int,
    cancel_event: threading.Event | None,
) -> Iterator[bytes]:
    """Read complete frames and require a successful exit, even after partial output."""
    # Reading stdout while stderr is an undrained PIPE can deadlock on a
    # damaged video. Keep diagnostics separate and only read their tail.
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=errors,
            bufsize=buffer_size,
            **_subprocess_kwargs(),
        )
        try:
            assert proc.stdout is not None
            while cancel_event is None or not cancel_event.is_set():
                frame = _read_exact(proc.stdout, frame_bytes)
                if frame is None:
                    break
                yield frame
            if cancel_event is not None and cancel_event.is_set():
                return
            rc = proc.wait(timeout=5)
            if rc:
                errors.seek(max(0, errors.tell() - 4096))
                tail = errors.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"FFmpeg 解码失败 (exit {rc}): {tail or '未知错误'}")
        finally:
            _terminate_process(proc)


def _crop_bgr(x: int, y: int, w: int, h: int) -> str:
    """Convert only the sampled ROI to BGR, then trim to exact coordinates.

    A bare format=bgr24 lets FFmpeg insert auto_scale *before* fps and
    crop. An explicit identity-size scale pins conversion after both.
    Keep four pixels for bicubic chroma interpolation. Align to the
    8-pixel dithering grid, preserving input width modulo 16 so swscale
    uses the same SIMD path. Let FFmpeg schedule the scaler threads.
    Converting NV12 directly to BGR can corrupt rows at slice boundaries
    with threaded swscale. Negotiate a planar layout for NV12 first.
    Other formats (including P010) can pass through the first scale.
    """
    left = max(0, (x - 4) // 16 * 16)
    top = max(0, (y - 4) // 8 * 8)
    # Discard whole blocks from the right. Clip padding at frame edges.
    width = f"iw-{left}-16*max(0,floor((iw-{x+w+4})/16))"
    height = f"ih-{top}-8*max(0,floor((ih-{y+h+4})/8))"
    return (
        f"crop='{width}':'{height}':{left}:{top}:exact=1,"
        "scale=iw:ih,noformat=nv12,scale=iw:ih,format=bgr24,"
        f"crop={w}:{h}:{x-left}:{y-top}:exact=1"
    )


def _stream_roi_frames_once(
    video_path: Path,
    roi_pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
    sample_fps: float,
    ffmpeg_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    cancel_event: threading.Event | None = None,
    use_hwaccel: bool = False,
    hdr_lut: np.ndarray | None = None,
    hwaccel_args: list[str] | None = None,
    gpu_device_id: int = GPU_DEVICE_AUTO,
) -> Iterator[tuple[float, dict[RoiRole, np.ndarray]]]:
    roles = list(roi_pixel_rects.keys())
    cmd: list[str] = [str(ffmpeg_path), "-hide_banner", "-v", "error", "-xerror"]
    if hwaccel_args is not None:
        cmd.extend(hwaccel_args)
    else:
        cmd.extend(_hwaccel_args(use_hwaccel, gpu_device_id=gpu_device_id))

    safe_start = max(0.0, float(start_sec))
    if safe_start > 0.0:
        cmd.extend(["-ss", f"{safe_start:.6f}"])

    cmd.extend(["-i", str(video_path)])

    fps_val = max(0.2, float(sample_fps))
    limit = end_sec if end_sec is not None and end_sec > safe_start else None
    if limit is not None:
        span = limit - safe_start
        # FFmpeg rounds output -t to the nearest filter tick. Decode through
        # the final partial cell and enforce the half-open range below.
        if fps_val in (5.0, 10.0, 20.0):
            grid = max(10, fps_val)
            span = math.ceil(span * grid - 1e-8) / grid
        cmd.extend(["-t", f"{span:.6f}"])

    if len(roles) == 1:
        role = roles[0]
        x, y, w, h = roi_pixel_rects[role]
        vf = f"{_sample_filter(fps_val)},{_crop_bgr(x, y, w, h)}"
        cmd.extend(["-vf", vf])
        out_w, out_h = w, h
    elif len(roles) == 2:
        r0, r1 = roles[0], roles[1]
        x0, y0, w0, h0 = roi_pixel_rects[r0]
        x1, y1, w1, h1 = roi_pixel_rects[r1]
        out_w = max(w0, w1)
        out_h = h0 + h1
        fc = (
            f"[0:v]{_sample_filter(fps_val)},split=2[v0][v1];"
            f"[v0]{_crop_bgr(x0, y0, w0, h0)},pad={out_w}:{h0}:0:0[c0];"
            f"[v1]{_crop_bgr(x1, y1, w1, h1)},pad={out_w}:{h1}:0:0[c1];"
            f"[c0][c1]vstack=inputs=2"
        )
        cmd.extend(["-filter_complex", fc])
    else:
        raise ValueError(f"Unsupported number of ROIs: {len(roles)}")

    cmd.extend(["-an", "-sn", "-dn", "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"])

    frame_bytes = out_w * out_h * 3
    stream = _decoded_frames(cmd, frame_bytes, max(frame_bytes * 2, 1024 * 1024), cancel_event)
    for frame_idx, raw in enumerate(stream):
        timestamp = _sample_time(safe_start, frame_idx, fps_val)
        if limit is not None and timestamp >= limit - 1e-8:
            continue

        stacked = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3))
        if len(roles) == 1:
            roi_img = (
                apply_hdr_lut(stacked, hdr_lut)
                if hdr_lut is not None
                else stacked.copy()
            )
            yield timestamp, {roles[0]: roi_img}
        else:
            r0, r1 = roles[0], roles[1]
            _, _, w0, h0 = roi_pixel_rects[r0]
            _, _, w1, h1 = roi_pixel_rects[r1]
            s0 = stacked[:h0, :w0]
            s1 = stacked[h0 : h0 + h1, :w1]
            yield timestamp, {
                r0: apply_hdr_lut(s0, hdr_lut) if hdr_lut is not None else s0.copy(),
                r1: apply_hdr_lut(s1, hdr_lut) if hdr_lut is not None else s1.copy(),
            }


def stream_roi_frames(
    video_path: Path,
    roi_pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
    sample_fps: float,
    ffmpeg_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    cancel_event: threading.Event | None = None,
    use_hwaccel: bool = True,
    hdr_lut: np.ndarray | None = None,
    gpu_device_id: int = GPU_DEVICE_AUTO,
) -> Iterator[tuple[float, dict[RoiRole, np.ndarray]]]:
    """Stream cropped ROI frames at ``sample_fps`` using a single FFmpeg decode pass.

    Automatically uses VideoToolbox on macOS and D3D11VA/DXVA2 (iGPU & dGPU) on
    Windows, transparently falling back to software decoding if hardware decoding
    fails before the first frame.
    """
    if not roi_pixel_rects:
        raise ValueError("roi_pixel_rects must not be empty")

    attempts = _hwaccel_attempts(use_hwaccel, gpu_device_id=gpu_device_id)
    last_idx = len(attempts) - 1
    for idx, (is_hw, hw_flags) in enumerate(attempts):
        yielded_any = False
        try:
            for item in _stream_roi_frames_once(
                video_path=video_path,
                roi_pixel_rects=roi_pixel_rects,
                sample_fps=sample_fps,
                ffmpeg_path=ffmpeg_path,
                start_sec=start_sec,
                end_sec=end_sec,
                cancel_event=cancel_event,
                use_hwaccel=is_hw,
                hdr_lut=hdr_lut,
                hwaccel_args=hw_flags,
                gpu_device_id=gpu_device_id,
            ):
                yielded_any = True
                yield item
            return
        except RuntimeError:
            if (
                yielded_any
                or idx == last_idx
                or (cancel_event is not None and cancel_event.is_set())
            ):
                raise


class _CombinedCancelEvent:
    """Thread-safe cancel signal merging an internal stop event with an external event."""

    def __init__(
        self,
        local_event: threading.Event,
        external_event: threading.Event | None = None,
    ) -> None:
        self._local = local_event
        self._external = external_event

    def is_set(self) -> bool:
        return self._local.is_set() or (
            self._external is not None and self._external.is_set()
        )


def _put_queue_item(
    q: queue.Queue[Any],
    item: Any,
    cancel_signal: _CombinedCancelEvent,
) -> bool:
    while not cancel_signal.is_set():
        try:
            q.put(item, timeout=0.05)
            return True
        except queue.Full:
            continue
    return False


_DEFAULT_SHARD_BUFFER_BYTES = 192 * 1024 * 1024


def _compute_shard_queue_maxsize(
    roi_pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
    n_shards: int,
    ordered: bool,
    max_buffer_bytes: int = _DEFAULT_SHARD_BUFFER_BYTES,
) -> int:
    frame_bytes = max(
        1,
        sum(
            max(1, int(w)) * max(1, int(h)) * 3
            for _x, _y, w, h in roi_pixel_rects.values()
        ),
    )
    budget = max(1, int(max_buffer_bytes))
    if ordered:
        per_shard = budget // (frame_bytes * max(1, int(n_shards)))
        return max(4, min(64, per_shard))
    return max(8, min(64, budget // frame_bytes))


def stream_roi_frames_sharded(
    video_path: Path,
    roi_pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
    sample_fps: float,
    ffmpeg_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    duration_sec: float = 0.0,
    cancel_event: threading.Event | None = None,
    use_hwaccel: bool = True,
    hdr_lut: np.ndarray | None = None,
    max_shards: int = 4,
    ordered: bool = True,
    min_shard_span_sec: float = 60.0,
    max_buffer_bytes: int = _DEFAULT_SHARD_BUFFER_BYTES,
    gpu_device_id: int = GPU_DEVICE_AUTO,
) -> Iterator[tuple[int, float, dict[RoiRole, np.ndarray]]]:
    """Stream cropped ROI frames concurrently across time-aligned shards on macOS & Windows.

    Falls back to single-stream ``stream_roi_frames`` when span is below
    ``min_shard_span_sec``, ``max_shards <= 1``, or on platforms without
    multi-shard support.
    Note that ``ordered=True`` only overlaps decode within that lookahead
    (head-of-line blocking is inherent), so callers such as Stage 1 should
    prefer ``ordered=False`` and sort by ``global_idx``.
    """
    if not roi_pixel_rects:
        raise ValueError("roi_pixel_rects must not be empty")

    fps_val = max(0.2, float(sample_fps))
    step = 1.0 / fps_val
    safe_start = max(0.0, float(start_sec))

    if end_sec is not None and float(end_sec) > safe_start:
        eff_end: float | None = (
            min(float(duration_sec), float(end_sec))
            if duration_sec > 0.0
            else float(end_sec)
        )
    elif duration_sec > 0.0:
        eff_end = float(duration_sec)
    else:
        eff_end = None

    if eff_end is not None and eff_end <= safe_start:
        return

    span_sec = (eff_end - safe_start) if eff_end is not None else 0.0
    total_steps = int(round(span_sec / step)) if eff_end is not None else 0
    eff_max_shards = _effective_windows_max_shards(max_shards, gpu_device_id=gpu_device_id)

    if (
        eff_end is None
        or span_sec < min_shard_span_sec
        or eff_max_shards <= 1
        or sys.platform not in ("darwin", "win32")
        or total_steps < 2
    ):
        stream_kwargs: dict[str, Any] = {
            "video_path": video_path,
            "roi_pixel_rects": roi_pixel_rects,
            "sample_fps": fps_val,
            "ffmpeg_path": ffmpeg_path,
            "start_sec": safe_start,
            "end_sec": eff_end,
            "cancel_event": cancel_event,
            "use_hwaccel": use_hwaccel,
            "hdr_lut": hdr_lut,
        }
        if gpu_device_id != GPU_DEVICE_AUTO:
            stream_kwargs["gpu_device_id"] = gpu_device_id
        for idx, (ts, role_frames) in enumerate(stream_roi_frames(**stream_kwargs)):
            yield idx, ts, role_frames
        return

    n_shards = min(
        eff_max_shards,
        max(2, int(span_sec // max(1.0, float(min_shard_span_sec)))),
        total_steps,
    )
    # Start both rates' shards on the same 200 ms cells, including partial tails.
    stride = {10.0: 2, 20.0: 4}.get(fps_val, 1)
    cells = max(1, round(span_sec * 5)) if stride > 1 else total_steps
    n_shards = min(n_shards, cells)
    bounds = [stride * round(i * cells / n_shards) for i in range(n_shards + 1)]

    local_cancel = threading.Event()
    shard_cancel = _CombinedCancelEvent(local_cancel, cancel_event)
    err_lock = threading.Lock()
    errors: list[BaseException] = []

    def _external_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    q_maxsize = _compute_shard_queue_maxsize(
        roi_pixel_rects=roi_pixel_rects,
        n_shards=n_shards,
        ordered=ordered,
        max_buffer_bytes=max_buffer_bytes,
    )
    if ordered:
        shard_queues: list[
            queue.Queue[tuple[int, float, dict[RoiRole, np.ndarray]] | None]
        ] = [queue.Queue(maxsize=q_maxsize) for _ in range(n_shards)]
    else:
        shared_q: queue.Queue[tuple[int, float, dict[RoiRole, np.ndarray]] | None] = (
            queue.Queue(maxsize=q_maxsize)
        )

    def _run_shard(shard_idx: int, k_start: int, k_next: int | None) -> None:
        target_q = shard_queues[shard_idx] if ordered else shared_q
        # The fps filter uses the last frame at or before a tick. Seek one
        # common cell earlier so a shard boundary cannot lose that frame.
        preroll = stride if k_start and fps_val in (5, 10, 20) else 0
        shard_start = safe_start + (k_start - preroll) / fps_val
        shard_end = (safe_start + (k_next / fps_val)) if k_next is not None else eff_end
        try:
            shard_kwargs: dict[str, Any] = {
                "video_path": video_path,
                "roi_pixel_rects": roi_pixel_rects,
                "sample_fps": fps_val,
                "ffmpeg_path": ffmpeg_path,
                "start_sec": shard_start,
                "end_sec": shard_end,
                "cancel_event": shard_cancel,
                "use_hwaccel": use_hwaccel,
                "hdr_lut": hdr_lut,
            }
            if gpu_device_id != GPU_DEVICE_AUTO:
                shard_kwargs["gpu_device_id"] = gpu_device_id
            for j, (_ts_local, role_frames) in enumerate(stream_roi_frames(**shard_kwargs)):
                if shard_cancel.is_set():
                    break
                if j < preroll:
                    continue
                global_idx = k_start + j - preroll
                if k_next is not None and global_idx >= k_next:
                    break
                ts = _sample_time(safe_start, global_idx, fps_val)
                if not _put_queue_item(target_q, (global_idx, ts, role_frames), shard_cancel):
                    break
        except BaseException as exc:
            if not _external_cancelled() and not local_cancel.is_set():
                with err_lock:
                    errors.append(exc)
                local_cancel.set()
        finally:
            if not shard_cancel.is_set():
                _put_queue_item(target_q, None, shard_cancel)

    threads: list[threading.Thread] = []
    for s in range(n_shards):
        k_s = bounds[s]
        k_next = bounds[s + 1] if s < n_shards - 1 else None
        t = threading.Thread(
            target=_run_shard,
            args=(s, k_s, k_next),
            name=f"FfmpegShard-{s}",
            daemon=True,
        )
        t.start()
        threads.append(t)

    try:
        if ordered:
            for s in range(n_shards):
                q = shard_queues[s]
                t = threads[s]
                while True:
                    if _external_cancelled():
                        local_cancel.set()
                        return
                    with err_lock:
                        if errors:
                            raise errors[0]
                    try:
                        item = q.get(timeout=0.05)
                    except queue.Empty:
                        if not t.is_alive() and q.empty():
                            with err_lock:
                                if errors:
                                    raise errors[0]
                            break
                        continue
                    if item is None:
                        break
                    if _external_cancelled():
                        local_cancel.set()
                        return
                    with err_lock:
                        if errors:
                            raise errors[0]
                    yield item
                    if _external_cancelled():
                        local_cancel.set()
                        return
        else:
            done_shards = 0
            while done_shards < n_shards:
                if _external_cancelled():
                    local_cancel.set()
                    return
                with err_lock:
                    if errors:
                        raise errors[0]
                try:
                    item = shared_q.get(timeout=0.05)
                except queue.Empty:
                    if all(not t.is_alive() for t in threads) and shared_q.empty():
                        break
                    continue
                if item is None:
                    done_shards += 1
                    continue
                if _external_cancelled():
                    local_cancel.set()
                    return
                with err_lock:
                    if errors:
                        raise errors[0]
                yield item
                if _external_cancelled():
                    local_cancel.set()
                    return
        with err_lock:
            if errors:
                raise errors[0]
    finally:
        local_cancel.set()
        for t in threads:
            t.join(timeout=5.0)


def extract_single_frame(
    video_path: Path,
    timestamp_sec: float,
    ffmpeg_path: Path,
    frame_size: tuple[int, int] | None = None,
    crop_rect: tuple[int, int, int, int] | None = None,
    hdr_lut: np.ndarray | None = None,
    use_hwaccel: bool = True,
    gpu_device_id: int = GPU_DEVICE_AUTO,
) -> np.ndarray | None:
    """Extract one BGR24 frame (full frame or cropped ROI) at ``timestamp_sec``."""
    if crop_rect is not None:
        x, y, w, h = crop_rect
        out_w, out_h = w, h
        vf_args = ["-vf", _crop_bgr(x, y, w, h)]
    else:
        if frame_size is None:
            meta = probe_video(video_path, ffmpeg_path)
            out_w, out_h = meta.width, meta.height
        else:
            out_w, out_h = frame_size
        vf_args = []

    expected = out_w * out_h * 3
    attempts = _hwaccel_attempts(use_hwaccel, gpu_device_id=gpu_device_id)
    for is_hw, hw_flags in attempts:
        flags = hw_flags if hw_flags is not None else _hwaccel_args(is_hw, gpu_device_id=gpu_device_id)
        cmd = [
            str(ffmpeg_path),
            "-hide_banner",
            "-v",
            "error",
            *flags,
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            str(video_path),
            *vf_args,
            "-frames:v",
            "1",
            "-an",
            "-sn",
            "-dn",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=20,
            **_subprocess_kwargs(),
        )
        if proc.returncode == 0 and len(proc.stdout) >= expected:
            frame = (
                np.frombuffer(proc.stdout[:expected], dtype=np.uint8)
                .reshape((out_h, out_w, 3))
                .copy()
            )
            return apply_hdr_lut(frame, hdr_lut)
    return None


def extract_fast_keyframe_crop(
    video_path: Path,
    timestamp_sec: float,
    ffmpeg_path: Path,
    crop_rect: tuple[int, int, int, int],
    output_size: tuple[int, int] | None = None,
    hdr_lut: np.ndarray | None = None,
    *,
    sample_window: tuple[float, float] | None = None,
) -> np.ndarray | None:
    """Fast-extract one BGR24 cropped ROI frame by jumping to nearest keyframe with ``nokey``."""
    x, y, w, h = crop_rect
    if output_size is not None and output_size != (w, h):
        out_w, out_h = max(1, int(output_size[0])), max(1, int(output_size[1]))
        vf = f"{_crop_bgr(x, y, w, h)},scale={out_w}:{out_h}"
    else:
        out_w, out_h = w, h
        vf = _crop_bgr(x, y, w, h)

    # A fast seek can land on an earlier keyframe. Filter on the original
    # video timeline, relative to the file start, before cropping.
    if sample_window is not None:
        start, end = sample_window
        vf = f"trim=start={start:.6f}:end={end:.6f},{vf}"

    expected = out_w * out_h * 3
    cmd = [
        str(ffmpeg_path),
        "-hide_banner",
        "-v",
        "error",
        *(["-copyts", "-start_at_zero"] if sample_window is not None else []),
        "-skip_frame",
        "nokey",
        "-noaccurate_seek",
        "-ss",
        f"{max(0.0, float(timestamp_sec)):.3f}",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-frames:v",
        "1",
        "-an",
        "-sn",
        "-dn",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=15,
            **_subprocess_kwargs(),
        )
    except Exception:
        return None
    if proc.returncode == 0 and len(proc.stdout) >= expected:
        frame = (
            np.frombuffer(proc.stdout[:expected], dtype=np.uint8)
            .reshape((out_h, out_w, 3))
            .copy()
        )
        return apply_hdr_lut(frame, hdr_lut)
    return None


def _merge_keep_ranges(
    keep_ranges: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    ordered = sorted((float(s), float(e)) for s, e in keep_ranges if float(e) >= float(s))
    if not ordered:
        return []
    merged: list[tuple[float, float]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _resolve_window_grid_step(src_fps: float, target_fps: float) -> int:
    """Return output-frame cadence for snapping ``extract_window_frames`` start times."""
    if abs(src_fps - target_fps) <= 1e-3:
        return 1
    src_int = max(1, int(round(src_fps)))
    tgt_int = max(1, int(round(target_fps)))
    step = tgt_int // math.gcd(src_int, tgt_int)
    max_step = max(1, int(round(0.25 * target_fps)))
    return step if step <= max_step else 1


def _extract_window_frames_once(
    video_path: Path,
    target_fps: float,
    crop_rect: tuple[int, int, int, int],
    safe_start: float,
    duration: float,
    ffmpeg_path: Path,
    cancel_event: threading.Event | None = None,
    use_hwaccel: bool = False,
    hdr_lut: np.ndarray | None = None,
    keep_ranges: list[tuple[float, float]] | None = None,
    start_grid_idx: int | None = None,
    hwaccel_args: list[str] | None = None,
    gpu_device_id: int = GPU_DEVICE_AUTO,
) -> list[tuple[float, np.ndarray]]:
    merged_ranges: list[tuple[float, float]] | None = None
    if keep_ranges is not None:
        if not keep_ranges:
            return []
        merged_ranges = _merge_keep_ranges(keep_ranges)
        if not merged_ranges:
            return []

    # Select on the uniform fps grid *before* scaling. Keep the source
    # indices because the raw pipe carries no timestamps. Passthrough
    # prevents FFmpeg from synthesizing copies in the skipped intervals.
    indices = None
    select = ""
    if merged_ranges and len(merged_ranges) <= 128:
        origin = start_grid_idx if start_grid_idx is not None else safe_start * target_fps
        ranges = []
        for a, b in merged_ranges:
            lo = max(0, math.ceil((a - 1e-9) * target_fps - origin))
            hi = min(math.ceil(duration * target_fps), math.floor((b + 1e-9) * target_fps - origin))
            if hi >= lo:
                if ranges and lo <= ranges[-1][1] + 1:
                    ranges[-1] = (ranges[-1][0], max(ranges[-1][1], hi))
                else:
                    ranges.append((lo, hi))
        if not ranges:
            return []
        indices = (i for lo, hi in ranges for i in range(lo, hi + 1))
        expr = "+".join(f"between(n,{lo},{hi})" for lo, hi in ranges)
        select = f"trim=end_frame={ranges[-1][1] + 1},select='{expr}',"

    x, y, w, h = crop_rect
    hw_flags = (
        hwaccel_args
        if hwaccel_args is not None
        else _hwaccel_args(use_hwaccel, gpu_device_id=gpu_device_id)
    )
    cmd = [
        str(ffmpeg_path),
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        *hw_flags,
        "-ss",
        f"{safe_start:.6f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.6f}",
        "-vf",
        f"fps={target_fps:.12g}:start_time=0,{select}{_crop_bgr(x, y, w, h)}",
        "-fps_mode",
        "passthrough",
        "-an",
        "-sn",
        "-dn",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "-",
    ]

    frame_bytes = w * h * 3
    frames: list[tuple[float, np.ndarray]] = []
    range_idx = 0
    stream = _decoded_frames(cmd, frame_bytes, max(frame_bytes * 4, 256 * 1024), cancel_event)
    for idx, raw in enumerate(stream):
        if indices is not None:
            idx = next(indices, None)
            if idx is None:
                raise RuntimeError("FFmpeg 返回帧数超过所选范围")
        ts = (
            (start_grid_idx + idx) / target_fps
            if start_grid_idx is not None
            else (safe_start + (idx / target_fps))
        )
        if merged_ranges is not None:
            while range_idx < len(merged_ranges) and ts > merged_ranges[range_idx][1] + 1e-9:
                range_idx += 1
            if range_idx >= len(merged_ranges) or ts < merged_ranges[range_idx][0] - 1e-9:
                continue
        raw_view = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
        arr = (
            apply_hdr_lut(raw_view, hdr_lut)
            if hdr_lut is not None
            else raw_view.copy()
        )
        frames.append((ts, arr))
    return frames


def extract_window_frames(
    video_path: Path,
    meta: VideoMeta,
    crop_rect: tuple[int, int, int, int],
    start_sec: float,
    end_sec: float,
    ffmpeg_path: Path,
    cancel_event: threading.Event | None = None,
    max_fps: float = 25.0,
    hdr_lut: np.ndarray | None = None,
    keep_ranges: list[tuple[float, float]] | None = None,
    use_hwaccel: bool = True,
    gpu_device_id: int = GPU_DEVICE_AUTO,
) -> list[tuple[float, np.ndarray]]:
    """Extract cropped frames at native (clamped 15–``max_fps``) FPS over a transition window."""
    merged_ranges: list[tuple[float, float]] | None = None
    if keep_ranges is not None:
        if not keep_ranges:
            return []
        merged_ranges = _merge_keep_ranges(keep_ranges)
        if not merged_ranges:
            return []

    safe_start = max(0.0, float(start_sec))
    safe_end = min(meta.duration_sec, float(end_sec)) if meta.duration_sec > 0 else float(end_sec)

    fps_cap = max(15.0, float(max_fps))
    src_fps = float(meta.fps or 25.0)
    target_fps = max(15.0, min(fps_cap, src_fps))
    grid_step = _resolve_window_grid_step(src_fps, target_fps)
    raw_grid_idx = math.floor(safe_start * target_fps + 1e-6)
    start_grid_idx = (raw_grid_idx // grid_step) * grid_step
    safe_start = start_grid_idx / target_fps
    duration = safe_end - safe_start
    if duration <= 0.01:
        return []

    def decode(hardware: bool, hw_flags: list[str] | None) -> list[tuple[float, np.ndarray]]:
        kwargs: dict[str, Any] = {
            "video_path": video_path,
            "target_fps": target_fps,
            "crop_rect": crop_rect,
            "safe_start": safe_start,
            "duration": duration,
            "ffmpeg_path": ffmpeg_path,
            "cancel_event": cancel_event,
            "use_hwaccel": hardware,
            "hdr_lut": hdr_lut,
            "keep_ranges": merged_ranges,
            "start_grid_idx": start_grid_idx,
        }
        if hw_flags is not None and hardware:
            kwargs["hwaccel_args"] = hw_flags
        if gpu_device_id != GPU_DEVICE_AUTO:
            kwargs["gpu_device_id"] = gpu_device_id
        return _extract_window_frames_once(**kwargs)

    attempts = _hwaccel_attempts(use_hwaccel, gpu_device_id=gpu_device_id)
    last_idx = len(attempts) - 1
    for idx, (is_hw, hw_flags) in enumerate(attempts):
        try:
            return decode(is_hw, hw_flags)
        except RuntimeError:
            if cancel_event is not None and cancel_event.is_set():
                return []
            if idx == last_idx:
                raise
            # The window is private until complete. Discard partial frames
            # before replaying the entire window with the next fallback.
    return []
