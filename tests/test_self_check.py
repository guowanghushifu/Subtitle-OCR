"""Frozen CLI self-check with redirected Windows standard streams."""

import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from subtitle_ocr import __main__ as cli
from subtitle_ocr import config
from subtitle_ocr.core import ffmpeg, ocr_engine, win_gpu


@pytest.mark.parametrize("recognized, expected_code", [("SubtitleOCR", 0), ("", 2)])
def test_windows_self_check_redirected_cp1252(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recognized: str, expected_code: int
) -> None:
    class CpuEngine:
        active_backend = "CPU (2线程，GPU不可用已回退)"
        supports_async_gpu_pipeline = False

        def recognize(self, image, min_confidence):
            return recognized, 0.99

        def release_cached_sessions(self, **kwargs):
            pass

    monkeypatch.setattr(config, "load_config", config.AppConfig)
    monkeypatch.setattr(config, "get_bundled_model_dir", lambda variant: tmp_path)
    monkeypatch.setattr(ocr_engine, "OcrEngine", lambda **kwargs: CpuEngine())
    monkeypatch.setattr(win_gpu, "enumerate_windows_gpus", lambda **kwargs: ())
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda path: None)
    log = tmp_path / "self check.log"
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="win32", stdout=out, stderr=err))
    code = cli.run_self_check(log)

    assert code == expected_code
    text = log.read_text(encoding="utf-8")
    assert CpuEngine.active_backend in text
    assert CpuEngine.active_backend in out.buffer.getvalue().decode("utf-8")
    if expected_code:
        assert "[FAIL]" in err.buffer.getvalue().decode("utf-8")
        assert "[PASS]" not in text
    else:
        assert "(medium)" in text and "[PASS]" in text
