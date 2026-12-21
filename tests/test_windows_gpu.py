"""Tests for Windows GPU enumeration, FFmpeg D3D11VA/DXVA2 acceleration, and DirectML runner."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import subtitle_ocr.core.ffmpeg as ffmpeg_mod
import subtitle_ocr.core.ocr_engine as ocr_engine_mod
from subtitle_ocr.config import AppConfig
from subtitle_ocr.core.directml_static import DirectMLRunner
from subtitle_ocr.core.ocr_engine import OcrEngine
from subtitle_ocr.core.win_gpu import (
    GPU_DEVICE_AUTO,
    GpuAdapterInfo,
    classify_discrete_gpu,
    deduplicate_adapters,
    get_total_ram_bytes,
    resolve_windows_gpu_order,
)
from subtitle_ocr.models import RoiRole, VideoMeta


def _make_hybrid_adapters() -> list[GpuAdapterInfo]:
    igpu = GpuAdapterInfo(
        device_id=0,
        name="Intel(R) Iris(R) Xe Graphics",
        vendor_id=0x8086,
        device_pci_id=0x46A6,
        dedicated_vram_bytes=128 * 1024**2,
        shared_memory_bytes=8 * 1024**3,
        output_count=1,
        is_software=False,
        is_discrete=False,
    )
    dgpu = GpuAdapterInfo(
        device_id=1,
        name="NVIDIA GeForce RTX 4060 Laptop GPU",
        vendor_id=0x10DE,
        device_pci_id=0x28E0,
        dedicated_vram_bytes=8 * 1024**3,
        shared_memory_bytes=8 * 1024**3,
        output_count=0,
        is_software=False,
        is_discrete=True,
    )
    warp = GpuAdapterInfo(
        device_id=2,
        name="Microsoft Basic Render Driver",
        vendor_id=0x1414,
        device_pci_id=0x008C,
        dedicated_vram_bytes=0,
        shared_memory_bytes=8 * 1024**3,
        output_count=0,
        is_software=True,
        is_discrete=False,
    )
    return [igpu, dgpu, warp]


def test_total_ram_bytes_cross_platform() -> None:
    ram = get_total_ram_bytes()
    assert ram >= 512 * 1024 * 1024


def test_classify_discrete_and_integrated_gpus() -> None:
    assert classify_discrete_gpu(0x8086, "Intel(R) UHD Graphics 770", 128 * 1024**2) is False
    assert classify_discrete_gpu(0x8086, "Intel(R) Iris(R) Xe Graphics", 128 * 1024**2) is False
    assert classify_discrete_gpu(0x1002, "AMD Radeon(TM) Graphics", 512 * 1024**2) is False
    assert classify_discrete_gpu(0x1002, "AMD Radeon 780M Graphics", 2 * 1024**3) is False
    assert classify_discrete_gpu(0x8086, "Intel(R) Arc(TM) A770 Graphics", 16 * 1024**3) is True
    assert classify_discrete_gpu(0x1002, "AMD Radeon RX 6800", 16 * 1024**3) is True
    assert classify_discrete_gpu(0x10DE, "NVIDIA GeForce RTX 4060", 8 * 1024**3) is True
    assert classify_discrete_gpu(0x1414, "Microsoft Basic Render Driver", 0, is_software=True) is False


def test_deduplicate_virtual_display_proxy_adapters() -> None:
    primary = GpuAdapterInfo(
        device_id=0,
        name="AMD Radeon RX 6800",
        vendor_id=0x1002,
        device_pci_id=0x73BF,
        dedicated_vram_bytes=16 * 1024**3,
        shared_memory_bytes=16 * 1024**3,
        subsys_id=0x67051EAE,
        revision=195,
        output_count=2,
        is_discrete=True,
    )
    proxy_clone_1 = GpuAdapterInfo(
        device_id=1,
        name="AMD Radeon RX 6800",
        vendor_id=0x1002,
        device_pci_id=0x73BF,
        dedicated_vram_bytes=16 * 1024**3,
        shared_memory_bytes=16 * 1024**3,
        subsys_id=0x67051EAE,
        revision=195,
        output_count=0,
        is_discrete=True,
    )
    distinct_igpu = GpuAdapterInfo(
        device_id=2,
        name="AMD Radeon(TM) Graphics",
        vendor_id=0x1002,
        device_pci_id=0x164E,
        dedicated_vram_bytes=512 * 1024**2,
        shared_memory_bytes=16 * 1024**3,
        subsys_id=0x11112222,
        revision=1,
        output_count=0,
        is_discrete=False,
    )
    deduped = deduplicate_adapters([primary, proxy_clone_1, distinct_igpu])
    assert [a.device_id for a in deduped] == [0, 2]


def test_resolve_windows_gpu_order_auto_pinned_and_igpu_only() -> None:
    adapters = _make_hybrid_adapters()

    # Auto mode: discrete GPU first, integrated GPU as fallback, software excluded
    auto_order = resolve_windows_gpu_order(GPU_DEVICE_AUTO, adapters=adapters)
    assert [a.device_id for a in auto_order] == [1, 0]
    assert auto_order[0].is_discrete is True
    assert auto_order[1].is_discrete is False

    # User explicitly pins integrated GPU (device_id=0): iGPU first, dGPU fallback
    pinned_igpu = resolve_windows_gpu_order(0, adapters=adapters)
    assert [a.device_id for a in pinned_igpu] == [0, 1]

    # Integrated-only machine: selects iGPU directly
    igpu_only = resolve_windows_gpu_order(GPU_DEVICE_AUTO, adapters=[adapters[0], adapters[2]])
    assert [a.device_id for a in igpu_only] == [0]

    # Software-only (e.g. headless CI runner): returns empty list
    sw_only = resolve_windows_gpu_order(GPU_DEVICE_AUTO, adapters=[adapters[2]])
    assert sw_only == []


def test_ffmpeg_windows_hwaccel_attempts_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hybrid = _make_hybrid_adapters()
    monkeypatch.setattr(ffmpeg_mod.sys, "platform", "win32")
    monkeypatch.setattr(
        ffmpeg_mod,
        "resolve_windows_gpu_order",
        lambda preferred_device_id=GPU_DEVICE_AUTO: resolve_windows_gpu_order(
            preferred_device_id, adapters=hybrid
        ),
    )

    attempts = ffmpeg_mod._hwaccel_attempts(True, GPU_DEVICE_AUTO)
    assert attempts == [
        (True, ["-hwaccel", "d3d11va", "-hwaccel_device", "1"]),
        (True, ["-hwaccel", "d3d11va", "-hwaccel_device", "0"]),
        (True, ["-hwaccel", "dxva2"]),
        (False, []),
    ]

    pinned_attempts = ffmpeg_mod._hwaccel_attempts(True, 0)
    assert pinned_attempts[0] == (True, ["-hwaccel", "d3d11va", "-hwaccel_device", "0"])
    assert pinned_attempts[1] == (True, ["-hwaccel", "d3d11va", "-hwaccel_device", "1"])

    assert ffmpeg_mod._hwaccel_attempts(False, GPU_DEVICE_AUTO) == [(False, [])]

    # Stream falls back through d3d11va (dGPU) -> d3d11va (iGPU) -> dxva2 -> software
    tried_flags: list[list[str] | None] = []

    def _fake_stream_once(**kwargs):
        tried_flags.append(kwargs.get("hwaccel_args"))
        if kwargs.get("use_hwaccel"):
            raise RuntimeError("hw decode failed")
        yield 0.1, {RoiRole.MAIN: np.zeros((16, 32, 3), dtype=np.uint8)}

    monkeypatch.setattr(ffmpeg_mod, "_stream_roi_frames_once", _fake_stream_once)
    frames = list(
        ffmpeg_mod.stream_roi_frames(
            video_path=tmp_path / "sample.mp4",
            roi_pixel_rects={RoiRole.MAIN: (0, 0, 32, 16)},
            sample_fps=5.0,
            ffmpeg_path=tmp_path / "ffmpeg.exe",
            use_hwaccel=True,
        )
    )
    assert len(frames) == 1
    assert tried_flags == [
        ["-hwaccel", "d3d11va", "-hwaccel_device", "1"],
        ["-hwaccel", "d3d11va", "-hwaccel_device", "0"],
        ["-hwaccel", "dxva2"],
        [],
    ]

    # Window extraction retries hardware plans then succeeds on software
    win_flags: list[tuple[bool, list[str] | None]] = []

    def _fake_window_once(**kwargs):
        win_flags.append((kwargs["use_hwaccel"], kwargs.get("hwaccel_args")))
        if kwargs["use_hwaccel"]:
            raise RuntimeError("hw window failed")
        return [(0.0, np.zeros((16, 32, 3), dtype=np.uint8))]

    monkeypatch.setattr(ffmpeg_mod, "_extract_window_frames_once", _fake_window_once)
    meta = VideoMeta(tmp_path / "sample.mp4", 320, 240, 25.0, 10.0)
    win_out = ffmpeg_mod.extract_window_frames(
        video_path=meta.path,
        meta=meta,
        crop_rect=(0, 0, 32, 16),
        start_sec=0.0,
        end_sec=1.0,
        ffmpeg_path=tmp_path / "ffmpeg.exe",
    )
    assert len(win_out) == 1
    assert [hw for hw, _ in win_flags] == [True, True, True, False]


def test_directml_runner_interface_parity_and_session_release() -> None:
    det_p = Path("assets/models/ppocrv6_small/PP-OCRv6_det_small.onnx")
    rec_p = Path("assets/models/ppocrv6_small/PP-OCRv6_rec_small.onnx")
    if not (det_p.exists() and rec_p.exists()):
        pytest.skip("PP-OCRv6 small models not present")

    runner = DirectMLRunner(
        det_path=det_p,
        rec_path=rec_p,
        model_variant="small",
        device_id=0,
        force_cpu_providers=True,
    )
    img = np.full((120, 560, 3), 245, dtype=np.uint8)
    cv2.putText(img, "DirectML Runner 2026", (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)

    boxes, txts, scores = runner.run(img)
    assert boxes is not None and len(boxes) >= 1
    assert any("DirectML" in t for t in txts)
    assert all(s >= 0.5 for s in scores)

    batch_out = runner.run_batch([img, img])
    assert len(batch_out) == 2
    assert batch_out[0][1] == batch_out[1][1]

    # Verify streaming bucket API and text batch API using a tight line crop
    all_pts = np.concatenate(boxes, axis=0)
    x1 = max(0, int(np.floor(all_pts[:, 0].min())) - 2)
    y1 = max(0, int(np.floor(all_pts[:, 1].min())) - 2)
    x2 = min(img.shape[1], int(np.ceil(all_pts[:, 0].max())) + 2)
    y2 = min(img.shape[0], int(np.ceil(all_pts[:, 1].max())) + 2)
    crop = img[y1:y2, x1:x2]

    probs = runner.run_rec_probs_batch([crop, np.zeros((0, 0, 3), dtype=np.uint8)])
    assert len(probs) == 2
    assert probs[0].probs.base is None
    streamed = [po for batch in runner.iter_rec_probs_bucket(probs[0].bucket_w, [crop]) for po in batch]
    assert len(streamed) == 1
    assert np.array_equal(streamed[0].probs, probs[0].probs)

    texts = runner.run_rec_texts_batch([crop])
    assert len(texts) == 1 and "DirectML" in texts[0][0]

    # Releasing sessions succeeds and lazy recreation works on subsequent call
    assert runner.release_cached_sessions(keep_rec=0, keep_det=0) == 2
    assert runner.release_cached_sessions(keep_rec=0, keep_det=0) == 0
    _, txts_after, _ = runner.run(img)
    assert any("DirectML" in t for t in txts_after)


def test_ocr_engine_windows_multi_gpu_fallback_to_igpu_and_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hybrid = _make_hybrid_adapters()
    monkeypatch.setattr(ocr_engine_mod.sys, "platform", "win32")
    monkeypatch.setattr(
        ocr_engine_mod,
        "resolve_windows_gpu_order",
        lambda preferred_device_id=GPU_DEVICE_AUTO: resolve_windows_gpu_order(
            preferred_device_id, adapters=hybrid
        ),
    )

    attempted_devices: list[int] = []

    class _FakeRunner:
        num_gpu_workers = 1
        batch_size = 8
        character_list = [" ", "a"]
        cached_rec_buckets = [192]

        def __init__(self, *, device_id: int, adapter=None, **_kwargs):
            attempted_devices.append(device_id)
            if device_id == 1:
                raise RuntimeError("dGPU DirectML init error")
            self.device_id = device_id
            self.adapter = adapter

    monkeypatch.setattr(ocr_engine_mod, "DirectMLRunner", _FakeRunner)
    eng = OcrEngine(use_gpu=True, model_variant="small")
    assert attempted_devices == [1, 0]
    assert eng.supports_async_gpu_pipeline is True
    assert eng.active_backend == "DirectML (Intel(R) Iris(R) Xe Graphics)"
    assert eng.active_gpu_adapter is not None and eng.active_gpu_adapter.device_id == 0

    # When all GPUs fail, transparently falls back to CPU
    def _always_fail(**_kwargs):
        raise RuntimeError("DirectML unavailable")

    monkeypatch.setattr(ocr_engine_mod, "DirectMLRunner", _always_fail)
    eng_cpu = OcrEngine(use_gpu=True, model_variant="small", cpu_threads=2)
    assert eng_cpu.supports_async_gpu_pipeline is False
    assert eng_cpu.active_backend == "CPU (2线程，GPU回退)"
    assert eng_cpu.fallback_reason == "DirectML unavailable"


def test_windows_decoder_follows_ocr_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ffmpeg_mod.sys, "platform", "win32")
    assert ffmpeg_mod.ocr_decode_options(False, 1) == {"use_hwaccel": False}
    assert ffmpeg_mod.ocr_decode_options(True, 1) == {"gpu_device_id": 1}
    assert ffmpeg_mod.ocr_decode_options(True, GPU_DEVICE_AUTO) == {}


def test_ocr_settings_legacy_positional_arguments() -> None:
    from subtitle_ocr.models import OcrSettings

    settings = OcrSettings(10, True, False, "small", 4)
    assert settings.model_variant == "small"
    assert settings.cpu_threads == 4
    assert settings.gpu_device_id == GPU_DEVICE_AUTO


def test_ocr_settings_gpu_device_id_persistence() -> None:
    cfg = AppConfig()
    assert cfg.ocr_settings.gpu_device_id == GPU_DEVICE_AUTO
    cfg.ocr_settings.gpu_device_id = 1
    restored = AppConfig.from_dict(cfg.to_dict())
    assert restored.ocr_settings.gpu_device_id == 1

    # Legacy config without gpu_device_id defaults cleanly to auto (-1)
    legacy = cfg.to_dict()
    legacy["ocr_settings"].pop("gpu_device_id", None)
    assert AppConfig.from_dict(legacy).ocr_settings.gpu_device_id == GPU_DEVICE_AUTO


def test_directml_concurrent_det_and_rec_share_device_lock() -> None:
    """Verify concurrent Det + Rec calls never race on the same DirectML device."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from subtitle_ocr.core.directml_static import _get_dml_device_lock

    assert _get_dml_device_lock(0) is _get_dml_device_lock(0)
    assert _get_dml_device_lock(0) is not _get_dml_device_lock(1)

    det_p = Path("assets/models/ppocrv6_small/PP-OCRv6_det_small.onnx")
    rec_p = Path("assets/models/ppocrv6_small/PP-OCRv6_rec_small.onnx")
    if not (det_p.exists() and rec_p.exists()):
        pytest.skip("PP-OCRv6 small models not present")

    engine = OcrEngine(use_gpu=True, model_variant="small")
    img = np.full((120, 560, 3), 245, dtype=np.uint8)
    cv2.putText(img, "Concurrent DirectML 2026", (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    item = engine.prepare_det_item(img)
    assert item is not None
    det_batch = np.stack([item.tensor_chw] * 4, axis=0)
    crop = img[32:92, 16:520]
    barrier = threading.Barrier(2)

    def _run_det_loop() -> int:
        barrier.wait(timeout=10.0)
        for _ in range(12):
            out = engine.run_det_tensor(item.bucket_h, item.bucket_w, det_batch, worker_idx=0)
            assert out.shape[0] == 4
        return 12

    def _run_rec_loop() -> int:
        barrier.wait(timeout=10.0)
        for _ in range(12):
            res = engine.run_rec_texts_batch([crop, crop, crop, crop])
            assert len(res) == 4
            assert all("Concurrent" in txt for txt, _ in res)
        return 12

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_det = pool.submit(_run_det_loop)
            f_rec = pool.submit(_run_rec_loop)
            assert f_det.result() == 12
            assert f_rec.result() == 12
    finally:
        engine.release_cached_sessions(keep_rec=0, keep_det=0)
