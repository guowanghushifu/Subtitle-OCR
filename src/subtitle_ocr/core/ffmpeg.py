"""FFmpeg/FFprobe discovery, video metadata probing, and ROI frame streaming."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import MACOS_FALLBACK_BIN_DIRS
from ..models import RoiRole, VideoMeta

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

    dirs.append(Path.cwd())

    # Deduplicate preserving order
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
    4) macOS Homebrew / MacPorts fallback directories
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

    return None


def find_ffprobe(ffmpeg_path: Path | None = None) -> Path | None:
    """Locate ffprobe alongside ffmpeg first, then PATH / macOS fallbacks."""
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
        "stream=width,height,r_frame_rate,avg_frame_rate,duration:stream_tags=rotate:stream_side_data=rotation:format=duration",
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

    return VideoMeta(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        duration_sec=max(0.0, duration_sec),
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

    return VideoMeta(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        duration_sec=duration_sec,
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
            return None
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


def _hwaccel_args(use_hwaccel: bool) -> list[str]:
    if use_hwaccel and sys.platform == "darwin":
        return ["-hwaccel", "videotoolbox"]
    return []


def _stream_roi_frames_once(
    video_path: Path,
    roi_pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
    sample_fps: float,
    ffmpeg_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    cancel_event: threading.Event | None = None,
    use_hwaccel: bool = False,
) -> Iterator[tuple[float, dict[RoiRole, np.ndarray]]]:
    roles = list(roi_pixel_rects.keys())
    cmd: list[str] = [str(ffmpeg_path), "-hide_banner", "-v", "error"]
    cmd.extend(_hwaccel_args(use_hwaccel))

    safe_start = max(0.0, float(start_sec))
    if safe_start > 0.0:
        cmd.extend(["-ss", f"{safe_start:.3f}"])

    cmd.extend(["-i", str(video_path)])

    if end_sec is not None and end_sec > safe_start:
        cmd.extend(["-t", f"{end_sec - safe_start:.3f}"])

    fps_val = max(0.2, float(sample_fps))

    if len(roles) == 1:
        role = roles[0]
        x, y, w, h = roi_pixel_rects[role]
        vf = f"fps={fps_val:.6g},crop={w}:{h}:{x}:{y}:exact=1"
        cmd.extend(["-vf", vf])
        out_w, out_h = w, h
    elif len(roles) == 2:
        r0, r1 = roles[0], roles[1]
        x0, y0, w0, h0 = roi_pixel_rects[r0]
        x1, y1, w1, h1 = roi_pixel_rects[r1]
        out_w = max(w0, w1)
        out_h = h0 + h1
        fc = (
            f"[0:v]fps={fps_val:.6g},split=2[v0][v1];"
            f"[v0]crop={w0}:{h0}:{x0}:{y0}:exact=1,format=bgr24,pad={out_w}:{h0}:0:0[c0];"
            f"[v1]crop={w1}:{h1}:{x1}:{y1}:exact=1,format=bgr24,pad={out_w}:{h1}:0:0[c1];"
            f"[c0][c1]vstack=inputs=2"
        )
        cmd.extend(["-filter_complex", fc])
    else:
        raise ValueError(f"Unsupported number of ROIs: {len(roles)}")

    cmd.extend(["-an", "-sn", "-dn", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"])

    frame_bytes = out_w * out_h * 3
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=max(frame_bytes * 2, 1024 * 1024),
        **_subprocess_kwargs(),
    )

    frame_idx = 0
    try:
        assert proc.stdout is not None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            raw = _read_exact(proc.stdout, frame_bytes)
            if raw is None:
                break

            timestamp = safe_start + ((frame_idx + 0.5) / fps_val)
            frame_idx += 1

            stacked = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3))
            if len(roles) == 1:
                yield timestamp, {roles[0]: stacked.copy()}
            else:
                r0, r1 = roles[0], roles[1]
                _, _, w0, h0 = roi_pixel_rects[r0]
                _, _, w1, h1 = roi_pixel_rects[r1]
                yield timestamp, {
                    r0: stacked[:h0, :w0].copy(),
                    r1: stacked[h0 : h0 + h1, :w1].copy(),
                }

        if cancel_event is None or not cancel_event.is_set():
            rc = proc.wait(timeout=5)
            if rc != 0 and frame_idx == 0:
                err = ""
                if proc.stderr is not None:
                    err = proc.stderr.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"FFmpeg 解码失败 (exit {rc}): {err or '未知错误'}")
    finally:
        _terminate_process(proc)


def stream_roi_frames(
    video_path: Path,
    roi_pixel_rects: dict[RoiRole, tuple[int, int, int, int]],
    sample_fps: float,
    ffmpeg_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    cancel_event: threading.Event | None = None,
    use_hwaccel: bool = True,
) -> Iterator[tuple[float, dict[RoiRole, np.ndarray]]]:
    """Stream cropped ROI frames at ``sample_fps`` using a single FFmpeg decode pass.

    Automatically uses VideoToolbox hardware decoding on macOS and transparently
    falls back to software decoding if hardware decoding fails before the first frame.
    """
    if not roi_pixel_rects:
        raise ValueError("roi_pixel_rects must not be empty")

    hw_active = bool(use_hwaccel and sys.platform == "darwin")
    if not hw_active:
        yield from _stream_roi_frames_once(
            video_path=video_path,
            roi_pixel_rects=roi_pixel_rects,
            sample_fps=sample_fps,
            ffmpeg_path=ffmpeg_path,
            start_sec=start_sec,
            end_sec=end_sec,
            cancel_event=cancel_event,
            use_hwaccel=False,
        )
        return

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
            use_hwaccel=True,
        ):
            yielded_any = True
            yield item
    except RuntimeError:
        if yielded_any or (cancel_event is not None and cancel_event.is_set()):
            raise
        yield from _stream_roi_frames_once(
            video_path=video_path,
            roi_pixel_rects=roi_pixel_rects,
            sample_fps=sample_fps,
            ffmpeg_path=ffmpeg_path,
            start_sec=start_sec,
            end_sec=end_sec,
            cancel_event=cancel_event,
            use_hwaccel=False,
        )


def extract_single_frame(
    video_path: Path,
    timestamp_sec: float,
    ffmpeg_path: Path,
    frame_size: tuple[int, int] | None = None,
    crop_rect: tuple[int, int, int, int] | None = None,
) -> np.ndarray | None:
    """Extract one BGR24 frame (full frame or cropped ROI) at ``timestamp_sec``."""
    if crop_rect is not None:
        x, y, w, h = crop_rect
        out_w, out_h = w, h
        vf_args = ["-vf", f"crop={w}:{h}:{x}:{y}:exact=1"]
    else:
        if frame_size is None:
            meta = probe_video(video_path, ffmpeg_path)
            out_w, out_h = meta.width, meta.height
        else:
            out_w, out_h = frame_size
        vf_args = []

    expected = out_w * out_h * 3
    attempts = [True, False] if sys.platform == "darwin" else [False]
    for use_hw in attempts:
        cmd = [
            str(ffmpeg_path),
            "-hide_banner",
            "-v",
            "error",
            *_hwaccel_args(use_hw),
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
            return (
                np.frombuffer(proc.stdout[:expected], dtype=np.uint8)
                .reshape((out_h, out_w, 3))
                .copy()
            )
    return None


def _extract_window_frames_once(
    video_path: Path,
    target_fps: float,
    crop_rect: tuple[int, int, int, int],
    safe_start: float,
    duration: float,
    ffmpeg_path: Path,
    cancel_event: threading.Event | None = None,
    use_hwaccel: bool = False,
) -> tuple[list[tuple[float, np.ndarray]], int]:
    x, y, w, h = crop_rect
    cmd = [
        str(ffmpeg_path),
        "-hide_banner",
        "-v",
        "error",
        *_hwaccel_args(use_hwaccel),
        "-ss",
        f"{safe_start:.6f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.6f}",
        "-vf",
        f"fps={target_fps:.8g}:start_time=0,crop={w}:{h}:{x}:{y}:exact=1",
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
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=max(frame_bytes * 4, 256 * 1024),
        **_subprocess_kwargs(),
    )

    frames: list[tuple[float, np.ndarray]] = []
    idx = 0
    rc = 0
    try:
        assert proc.stdout is not None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            raw = _read_exact(proc.stdout, frame_bytes)
            if raw is None:
                break
            ts = safe_start + (idx / target_fps)
            idx += 1
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
            frames.append((ts, arr))
        if cancel_event is None or not cancel_event.is_set():
            rc = proc.wait(timeout=5)
    finally:
        _terminate_process(proc)

    return frames, rc


def extract_window_frames(
    video_path: Path,
    meta: VideoMeta,
    crop_rect: tuple[int, int, int, int],
    start_sec: float,
    end_sec: float,
    ffmpeg_path: Path,
    cancel_event: threading.Event | None = None,
    max_fps: float = 25.0,
) -> list[tuple[float, np.ndarray]]:
    """Extract cropped frames at native (clamped 15–``max_fps``) FPS over a transition window."""
    safe_start = max(0.0, float(start_sec))
    safe_end = min(meta.duration_sec, float(end_sec)) if meta.duration_sec > 0 else float(end_sec)

    fps_cap = max(15.0, float(max_fps))
    src_fps = float(meta.fps or 25.0)
    target_fps = max(15.0, min(fps_cap, src_fps))
    if 15.0 <= src_fps <= fps_cap:
        safe_start = math.floor(safe_start * src_fps + 1e-6) / src_fps
    duration = safe_end - safe_start
    if duration <= 0.01:
        return []
    if sys.platform == "darwin":
        frames, rc = _extract_window_frames_once(
            video_path=video_path,
            target_fps=target_fps,
            crop_rect=crop_rect,
            safe_start=safe_start,
            duration=duration,
            ffmpeg_path=ffmpeg_path,
            cancel_event=cancel_event,
            use_hwaccel=True,
        )
        if frames or rc == 0 or (cancel_event is not None and cancel_event.is_set()):
            return frames

    frames, _ = _extract_window_frames_once(
        video_path=video_path,
        target_fps=target_fps,
        crop_rect=crop_rect,
        safe_start=safe_start,
        duration=duration,
        ffmpeg_path=ffmpeg_path,
        cancel_event=cancel_event,
        use_hwaccel=False,
    )
    return frames
