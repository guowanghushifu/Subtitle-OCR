"""Unit tests for GitHub Releases update checking and SemVer/asset helpers."""

from __future__ import annotations

import importlib.metadata
import io
import json
import ssl
import tomllib
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from subtitle_ocr import __version__
from subtitle_ocr.constants import APP_VERSION, resolve_app_version
from subtitle_ocr.core.updater import (
    ReleaseAsset,
    ReleaseInfo,
    UpdateStatus,
    check_for_updates,
    format_asset_size,
    format_published_date,
    is_newer_version,
    normalize_version,
    parse_semver,
    select_platform_asset,
)


class _FakeResponse:
    def __init__(
        self,
        body: bytes = b"",
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
        url: str = "",
    ) -> None:
        self._body = body
        self.status = status
        self.headers = headers or {}
        self._url = url

    def read(self) -> bytes:
        return self._body

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _sample_release_payload(
    *,
    tag_name: str = "v0.1.5",
    body: str = "## 更新内容\n- 修复若干问题",
    prerelease: bool = False,
    draft: bool = False,
) -> dict[str, Any]:
    ver = tag_name.lstrip("v")
    return {
        "tag_name": tag_name,
        "name": f"SubtitleOCR {tag_name}",
        "html_url": f"https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/{tag_name}",
        "body": body,
        "published_at": "2026-12-13T10:00:00Z",
        "prerelease": prerelease,
        "draft": draft,
        "assets": [
            {
                "name": f"SubtitleOCR-v{ver}-macOS-arm64.dmg.sha256",
                "browser_download_url": f"https://github.com/guowanghushifu/Subtitle-OCR/releases/download/{tag_name}/SubtitleOCR-v{ver}-macOS-arm64.dmg.sha256",
                "size": 96,
            },
            {
                "name": f"SubtitleOCR-v{ver}-macOS-arm64.dmg",
                "browser_download_url": f"https://github.com/guowanghushifu/Subtitle-OCR/releases/download/{tag_name}/SubtitleOCR-v{ver}-macOS-arm64.dmg",
                "size": 180 * 1024 * 1024,
            },
            {
                "name": f"SubtitleOCR-v{ver}-macOS-x86_64.dmg",
                "browser_download_url": f"https://github.com/guowanghushifu/Subtitle-OCR/releases/download/{tag_name}/SubtitleOCR-v{ver}-macOS-x86_64.dmg",
                "size": 190 * 1024 * 1024,
            },
            {
                "name": f"SubtitleOCR-v{ver}-Windows-x64.zip",
                "browser_download_url": f"https://github.com/guowanghushifu/Subtitle-OCR/releases/download/{tag_name}/SubtitleOCR-v{ver}-Windows-x64.zip",
                "size": 170 * 1024 * 1024,
            },
        ],
    }


def test_semver_normalization_parsing_and_comparison() -> None:
    assert normalize_version("  v0.1.5 ") == "0.1.5"
    assert normalize_version("V1.2.3") == "1.2.3"
    assert normalize_version("0.1.4") == "0.1.4"

    assert parse_semver("0.2.0") == parse_semver("v0.2")
    assert parse_semver("0.0.0") == ((0,), 1, ())
    assert parse_semver("") is None
    assert parse_semver("not-a-version") is None
    assert parse_semver("1.2..3") is None
    assert parse_semver("1.0.0-alpha.") is None
    assert parse_semver("vv1.0.0") is None

    assert is_newer_version("v0.1.5", "0.1.4") is True
    assert is_newer_version("0.10.0", "0.2.0") is True
    assert is_newer_version("0.2", "0.2.0") is False
    assert is_newer_version("0.1.4", "0.1.4") is False
    assert is_newer_version("0.1.3", "0.1.4") is False
    assert is_newer_version("0.2.0", "0.2.0-rc.1") is True
    assert is_newer_version("0.2.0-rc.1", "0.2.0") is False
    assert is_newer_version("0.2.0-alpha.10", "0.2.0-alpha.2") is True
    assert is_newer_version("0.2.0-beta.1", "0.2.0-alpha.99") is True
    assert is_newer_version("0.2.0-alpha.1", "0.2.0-alpha") is True
    assert is_newer_version("0.1.4+build.9", "0.1.4") is False
    assert is_newer_version("invalid", "0.1.4") is False


def test_platform_asset_selection_and_formatting() -> None:
    release = ReleaseInfo.from_dict(_sample_release_payload())
    assert release is not None

    mac_arm = select_platform_asset(release, platform_name="darwin", machine="arm64")
    assert mac_arm is not None
    assert mac_arm.name == "SubtitleOCR-v0.1.5-macOS-arm64.dmg"

    mac_intel = select_platform_asset(release, platform_name="darwin", machine="x86_64")
    assert mac_intel is not None
    assert mac_intel.name == "SubtitleOCR-v0.1.5-macOS-x86_64.dmg"

    win_x64 = select_platform_asset(release, platform_name="win32", machine="AMD64")
    assert win_x64 is not None
    assert win_x64.name == "SubtitleOCR-v0.1.5-Windows-x64.zip"

    linux_asset = select_platform_asset(release, platform_name="linux", machine="x86_64")
    assert linux_asset is None

    sha_only = ReleaseInfo(
        tag_name="v0.1.5",
        version="0.1.5",
        name="v0.1.5",
        html_url="https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/v0.1.5",
        assets=(
            ReleaseAsset(
                name="SubtitleOCR-v0.1.5-macOS-arm64.dmg.sha256",
                download_url="https://example.com/a.dmg.sha256",
                size_bytes=90,
            ),
        ),
    )
    assert select_platform_asset(sha_only, platform_name="darwin", machine="arm64") is None

    zip_fallback = ReleaseInfo(
        tag_name="v0.1.5",
        version="0.1.5",
        name="v0.1.5",
        html_url="https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/v0.1.5",
        assets=(
            ReleaseAsset(
                name="SubtitleOCR-v0.1.5-macOS-arm64.zip",
                download_url="https://example.com/a.zip",
                size_bytes=1024,
            ),
        ),
    )
    assert select_platform_asset(zip_fallback, platform_name="darwin", machine="arm64") is not None

    assert format_asset_size(0) == ""
    assert format_asset_size(512) == "512 B"
    assert format_asset_size(2048) == "2.0 KB"
    assert format_asset_size(180 * 1024 * 1024) == "180.0 MB"
    assert format_published_date("2026-12-13T10:00:00Z") == "2026-12-13"


def test_release_info_from_dict_validation() -> None:
    assert ReleaseInfo.from_dict(None) is None
    assert ReleaseInfo.from_dict({"tag_name": "v0.1.5", "html_url": "javascript:alert(1)"}) is None
    assert ReleaseInfo.from_dict({"tag_name": "bad", "html_url": "https://example.com/r"}) is None

    parsed = ReleaseInfo.from_dict(
        {
            "tag_name": "v0.1.5",
            "html_url": "https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/v0.1.5",
            "assets": [
                {"name": "bad", "download_url": "ftp://example.com/bad.dmg"},
                {"name": "good.dmg", "download_url": "https://example.com/good.dmg", "size": "1234"},
            ],
        }
    )
    assert parsed is not None
    assert parsed.version == "0.1.5"
    assert len(parsed.assets) == 1
    assert parsed.assets[0].size_bytes == 1234


def test_check_for_updates_200_newer_and_up_to_date() -> None:
    seen_headers: list[dict[str, str]] = []

    def opener_newer(req: Any, timeout: float) -> _FakeResponse:
        assert timeout == 5.0
        seen_headers.append({k.lower(): v for k, v in req.header_items()})
        return _FakeResponse(
            json.dumps(_sample_release_payload(tag_name="v0.1.5")).encode("utf-8"),
            status=200,
            headers={"ETag": '"etag-v015"'},
        )

    res = check_for_updates(
        "0.1.4",
        etag='"orphan-etag"',
        cached_release=None,
        timeout_sec=5.0,
        opener=opener_newer,
    )
    assert res.status is UpdateStatus.UPDATE_AVAILABLE
    assert res.release is not None
    assert res.release.version == "0.1.5"
    assert res.etag == '"etag-v015"'
    assert res.from_cache is False
    # Orphan ETag without valid cached_release must NOT send If-None-Match
    assert "if-none-match" not in seen_headers[0]
    assert seen_headers[0]["accept"] == "application/vnd.github+json"
    assert seen_headers[0]["user-agent"] == "SubtitleOCR/0.1.4"

    res_same = check_for_updates("0.1.5", timeout_sec=5.0, opener=opener_newer)
    assert res_same.status is UpdateStatus.UP_TO_DATE
    assert res_same.release is not None

    res_dev = check_for_updates("0.2.0", timeout_sec=5.0, opener=opener_newer)
    assert res_dev.status is UpdateStatus.UP_TO_DATE


def test_check_for_updates_filters_draft_and_prerelease() -> None:
    for flags in ({"draft": True}, {"prerelease": True}):
        payload = _sample_release_payload(tag_name="v0.2.0", **flags)
        res = check_for_updates(
            "0.1.4",
            opener=lambda _req, timeout: _FakeResponse(json.dumps(payload).encode("utf-8")),
        )
        assert res.status is UpdateStatus.UP_TO_DATE
        assert res.release is None


@pytest.mark.parametrize(
    "stable, expected",
    [("v0.2.0", "0.3.0-beta.10"), ("v0.3.0", "0.3.0"), ("v0.3.1", "0.3.1")],
)
def test_beta_checks_both_channels_in_semver_order(stable, expected):
    releases = [
        _sample_release_payload(tag_name="v0.4.0-beta.1", prerelease=True, draft=True),
        _sample_release_payload(tag_name="v0.4.0-rc.1", prerelease=True),
        _sample_release_payload(tag_name="v0.4.0-alpha.1"),
        _sample_release_payload(tag_name="v0.4.0", prerelease=True),
        _sample_release_payload(tag_name="invalid"),
        _sample_release_payload(tag_name="v0.3.0-beta.9", prerelease=True),
        _sample_release_payload(tag_name=stable),
        _sample_release_payload(tag_name="v0.3.0-beta.10", prerelease=True),
    ]

    def opener(req, timeout):
        assert req.full_url.endswith("/releases?per_page=100")
        return _FakeResponse(json.dumps(releases).encode())

    result = check_for_updates("v0.3.0-beta.8", opener=opener)
    assert result.status == UpdateStatus.UPDATE_AVAILABLE
    assert result.release.version == expected
    assert result.release.body and result.release.assets


def test_beta_checks_all_pages_without_reusing_first_page_etag():
    def opener(req, timeout):
        if req.full_url.endswith("&page=2"):
            releases = [_sample_release_payload(tag_name="v0.4.0-beta.1", prerelease=True)]
            return _FakeResponse(json.dumps(releases).encode(), headers={"ETag": '"two"'})
        releases = [_sample_release_payload(tag_name="v0.3.0")]
        return _FakeResponse(
            json.dumps(releases).encode(),
            headers={"Link": f'<{req.full_url}&page=2>; rel="next"', "ETag": '"one"'},
        )

    result = check_for_updates("v0.3.0-beta.5", opener=opener)
    assert result.status == UpdateStatus.UPDATE_AVAILABLE
    assert result.release.version == "0.4.0-beta.1"
    assert not result.etag


def test_beta_cache_is_not_offered_to_stable_users():
    beta = _sample_release_payload(tag_name="v0.3.0-beta.5", prerelease=True)

    def cached(req, timeout):
        assert req.get_header("If-none-match") == '"beta"'
        return _FakeResponse(status=304)

    def stable(req, timeout):
        assert req.full_url.endswith("/releases/latest")
        assert req.get_header("If-none-match") is None
        return _FakeResponse(json.dumps(dict(beta, prerelease=False)).encode())

    for current, status in (("0.3.0-beta.4", UpdateStatus.UPDATE_AVAILABLE),
                            ("0.3.0-beta.5", UpdateStatus.UP_TO_DATE)):
        result = check_for_updates(current, cached_release=beta, etag='"beta"', opener=cached)
        assert result.from_cache and result.release.version == "0.3.0-beta.5"
        assert result.status == status
    result = check_for_updates("0.2.0", cached_release=beta, etag='"beta"', opener=stable)
    assert result.status == UpdateStatus.UP_TO_DATE
    assert result.release is None


def test_check_for_updates_304_cache_handling() -> None:
    cached_payload = ReleaseInfo.from_dict(_sample_release_payload(tag_name="v0.1.5"))
    assert cached_payload is not None
    cached_dict = cached_payload.to_dict()
    seen_if_none_match: list[str | None] = []

    def opener_304_http_error(req: Any, timeout: float) -> _FakeResponse:
        del timeout
        headers = {k.lower(): v for k, v in req.header_items()}
        seen_if_none_match.append(headers.get("if-none-match"))
        raise urllib.error.HTTPError(
            req.full_url,
            304,
            "Not Modified",
            {"ETag": '"etag-v015"'},  # type: ignore[arg-type]
            io.BytesIO(b""),
        )

    res_cached_newer = check_for_updates(
        "0.1.4",
        etag='"etag-v015"',
        cached_release=cached_dict,
        opener=opener_304_http_error,
    )
    assert seen_if_none_match == ['"etag-v015"']
    assert res_cached_newer.status is UpdateStatus.UPDATE_AVAILABLE
    assert res_cached_newer.from_cache is True
    assert res_cached_newer.release is not None
    assert res_cached_newer.release.version == "0.1.5"

    res_cached_upgraded = check_for_updates(
        "0.1.5",
        etag='"etag-v015"',
        cached_release=cached_dict,
        opener=opener_304_http_error,
    )
    assert res_cached_upgraded.status is UpdateStatus.UP_TO_DATE
    assert res_cached_upgraded.from_cache is True


def test_check_for_updates_404_and_rate_limit_redirect_fallback() -> None:
    def opener_404(req: Any, timeout: float) -> _FakeResponse:
        del timeout
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))  # type: ignore[arg-type]

    res_404 = check_for_updates("0.1.4", opener=opener_404)
    assert res_404.status is UpdateStatus.UP_TO_DATE
    assert res_404.release is None

    def opener_403_then_redirect(req: Any, timeout: float) -> _FakeResponse:
        del timeout
        if "api.github.com" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b""))  # type: ignore[arg-type]
        return _FakeResponse(
            b"",
            status=200,
            url="https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/v0.1.6",
        )

    res_fallback = check_for_updates("0.1.4", opener=opener_403_then_redirect)
    assert res_fallback.status is UpdateStatus.UPDATE_AVAILABLE
    assert res_fallback.release is not None
    assert res_fallback.release.version == "0.1.6"
    assert res_fallback.release.html_url.endswith("/releases/tag/v0.1.6")

    # A stable redirect can prove an upgrade but cannot rule out newer betas.
    assert check_for_updates("0.1.6-beta.1", opener=opener_403_then_redirect).status == UpdateStatus.UPDATE_AVAILABLE
    assert check_for_updates("0.3.0-beta.1", opener=opener_403_then_redirect).status == UpdateStatus.ERROR

    def opener_429_then_prerelease_redirect(req: Any, timeout: float) -> _FakeResponse:
        del timeout
        if "api.github.com" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b""))  # type: ignore[arg-type]
        return _FakeResponse(
            b"",
            status=200,
            url="https://github.com/guowanghushifu/Subtitle-OCR/releases/tag/v0.2.0-beta.1",
        )

    res_pre = check_for_updates("0.1.4", opener=opener_429_then_prerelease_redirect)
    assert res_pre.status is UpdateStatus.UP_TO_DATE
    assert res_pre.release is None

    def opener_403_and_fallback_fail(req: Any, timeout: float) -> _FakeResponse:
        del timeout
        if "api.github.com" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b""))  # type: ignore[arg-type]
        raise urllib.error.URLError("offline")

    res_both_fail = check_for_updates("0.1.4", opener=opener_403_and_fallback_fail)
    assert res_both_fail.status is UpdateStatus.ERROR
    assert "受限" in res_both_fail.error_message


def test_check_for_updates_network_tls_and_json_errors() -> None:
    def opener_timeout(_req: Any, timeout: float) -> _FakeResponse:
        del timeout
        raise urllib.error.URLError(TimeoutError("timed out"))

    res_timeout = check_for_updates("0.1.4", opener=opener_timeout)
    assert res_timeout.status is UpdateStatus.ERROR
    assert "超时" in res_timeout.error_message

    def opener_ssl(_req: Any, timeout: float) -> _FakeResponse:
        del timeout
        raise urllib.error.URLError(ssl.SSLError("cert verify failed"))

    res_ssl = check_for_updates("0.1.4", opener=opener_ssl)
    assert res_ssl.status is UpdateStatus.ERROR
    assert "证书" in res_ssl.error_message

    def opener_bad_json(_req: Any, timeout: float) -> _FakeResponse:
        del timeout
        return _FakeResponse(b"{not-json", status=200)

    res_json = check_for_updates("0.1.4", opener=opener_bad_json)
    assert res_json.status is UpdateStatus.ERROR
    assert "解析" in res_json.error_message


def test_resolve_app_version_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    expected_version = str(tomllib.loads(pyproject_path.read_text(encoding="utf-8"))["project"]["version"])
    assert APP_VERSION == expected_version
    assert __version__ == APP_VERSION

    # 1) Frozen _MEIPASS APP_VERSION overrides pyproject.toml
    fake_meipass = tmp_path / "meipass"
    fake_meipass.mkdir()
    (fake_meipass / "APP_VERSION").write_text("v0.9.9\n", encoding="utf-8")
    assert resolve_app_version(meipass=fake_meipass, pyproject_path=pyproject_path) == "0.9.9"

    # 2) Custom pyproject.toml resolves [project].version when not frozen
    custom_pp = tmp_path / "pyproject.toml"
    custom_pp.write_text('[project]\nname = "subtitle-ocr"\nversion = "1.2.3"\n', encoding="utf-8")
    assert resolve_app_version(meipass=None, pyproject_path=custom_pp) == "1.2.3"

    # 3) Missing pyproject.toml falls back to importlib.metadata.version
    missing_pp = tmp_path / "missing_pyproject.toml"
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "2.3.4")
    assert resolve_app_version(meipass=None, pyproject_path=missing_pp) == "2.3.4"

    # 4) Missing pyproject.toml and PackageNotFoundError falls back to "0.0.0"
    def _raise_not_found(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", _raise_not_found)
    assert resolve_app_version(meipass=None, pyproject_path=missing_pp) == "0.0.0"
