"""Silent GitHub Releases update checker (pure stdlib HTTP + SemVer comparison)."""

from __future__ import annotations

import json
import platform
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from ..constants import (
    APP_VERSION,
    GITHUB_LATEST_RELEASE_API_URL,
    GITHUB_LATEST_RELEASE_PAGE_URL,
    GITHUB_RELEASES_API_URL,
    UPDATE_CHECK_TIMEOUT_SEC,
)

_SEMVER_RE = re.compile(
    r"^[vV]?(\d+(?:\.\d+)*)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)
_RELEASE_TAG_PATH_RE = re.compile(r"/releases/tag/([^/?#]+)$")
_IGNORED_ASSET_SUFFIXES = (".sha256", ".sha512", ".sig", ".asc", ".txt")

ParsedSemVer = tuple[tuple[int, ...], int, tuple[tuple[int, int | str], ...]]


def normalize_version(raw: str) -> str:
    """Strip whitespace and a single leading 'v'/'V' prefix from a version string."""
    text = str(raw or "").strip()
    if text[:1] in ("v", "V"):
        text = text[1:]
    return text.strip()


def parse_semver(raw: str) -> ParsedSemVer | None:
    """Parse a version tag into a comparable tuple, or return None if invalid."""
    text = str(raw or "").strip()
    if not text:
        return None
    match = _SEMVER_RE.match(text)
    if match is None:
        return None

    core_str, pre_str = match.group(1), match.group(2)
    core_nums = [int(part) for part in core_str.split(".")]
    while len(core_nums) > 1 and core_nums[-1] == 0:
        core_nums.pop()

    if pre_str is None:
        return (tuple(core_nums), 1, ())

    pre_parts = pre_str.split(".")
    if any(part == "" for part in pre_parts):
        return None

    pre_tokens: list[tuple[int, int | str]] = []
    for part in pre_parts:
        if part.isdigit():
            pre_tokens.append((0, int(part)))
        else:
            pre_tokens.append((1, part.lower()))
    return (tuple(core_nums), 0, tuple(pre_tokens))


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if *latest* represents a strictly newer SemVer than *current*."""
    parsed_latest = parse_semver(latest)
    parsed_current = parse_semver(current)
    if parsed_latest is None or parsed_current is None:
        return False
    return parsed_latest > parsed_current


def _is_http_url(url: str) -> bool:
    lower = url.strip().lower()
    return lower.startswith("https://") or lower.startswith("http://")


@dataclass(frozen=True, slots=True)
class ReleaseAsset:
    """Downloadable artifact attached to a GitHub Release."""

    name: str
    download_url: str
    size_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "download_url": self.download_url,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ReleaseAsset | None":
        if not isinstance(data, dict):
            return None
        name = str(data.get("name") or "").strip()
        url = str(data.get("download_url") or data.get("browser_download_url") or "").strip()
        if not name or not _is_http_url(url):
            return None
        raw_size = data.get("size_bytes", data.get("size", 0))
        try:
            size_bytes = max(0, int(raw_size or 0))
        except (TypeError, ValueError):
            size_bytes = 0
        return cls(name=name, download_url=url, size_bytes=size_bytes)


@dataclass(frozen=True, slots=True)
class ReleaseInfo:
    """Metadata describing a published GitHub Release."""

    tag_name: str
    version: str
    name: str
    html_url: str
    body: str = ""
    published_at: str = ""
    prerelease: bool = False
    draft: bool = False
    assets: tuple[ReleaseAsset, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag_name": self.tag_name,
            "version": self.version,
            "name": self.name,
            "html_url": self.html_url,
            "body": self.body,
            "published_at": self.published_at,
            "prerelease": self.prerelease,
            "draft": self.draft,
            "assets": [asset.to_dict() for asset in self.assets],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ReleaseInfo | None":
        if not isinstance(data, dict):
            return None
        tag_name = str(data.get("tag_name") or "").strip()
        version = normalize_version(str(data.get("version") or tag_name))
        if not tag_name:
            tag_name = f"v{version}" if version else ""
        html_url = str(data.get("html_url") or "").strip()
        if not tag_name or not version or parse_semver(version) is None or not _is_http_url(html_url):
            return None

        name = str(data.get("name") or tag_name).strip() or tag_name
        body = str(data.get("body") or "")
        published_at = str(data.get("published_at") or "").strip()
        prerelease = bool(data.get("prerelease", False))
        draft = bool(data.get("draft", False))

        raw_assets = data.get("assets")
        assets: list[ReleaseAsset] = []
        if isinstance(raw_assets, (list, tuple)):
            for item in raw_assets:
                parsed = ReleaseAsset.from_dict(item)
                if parsed is not None:
                    assets.append(parsed)

        return cls(
            tag_name=tag_name,
            version=version,
            name=name,
            html_url=html_url,
            body=body,
            published_at=published_at,
            prerelease=prerelease,
            draft=draft,
            assets=tuple(assets),
        )


class UpdateStatus(str, Enum):
    """Outcome of a single update check attempt."""

    UPDATE_AVAILABLE = "update_available"
    UP_TO_DATE = "up_to_date"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class UpdateCheckResult:
    """Structured result returned by :func:`check_for_updates`."""

    status: UpdateStatus
    current_version: str
    release: ReleaseInfo | None = None
    etag: str = ""
    from_cache: bool = False
    error_message: str = ""
    checked_at: float = 0.0


def _contains_any_token(text: str, tokens: tuple[str, ...]) -> bool:
    return any(tok in text for tok in tokens)


def select_platform_asset(
    release: ReleaseInfo,
    platform_name: str | None = None,
    machine: str | None = None,
) -> ReleaseAsset | None:
    """Pick the most suitable installer/archive asset for the current OS & CPU."""
    plat = (platform_name or sys.platform).lower()
    arch = (machine or platform.machine()).lower()

    candidates = [
        asset
        for asset in release.assets
        if not asset.name.lower().endswith(_IGNORED_ASSET_SUFFIXES)
    ]
    if not candidates:
        return None

    if plat == "darwin":
        is_arm = _contains_any_token(arch, ("arm64", "aarch64"))
        arch_tokens = ("arm64", "aarch64") if is_arm else ("x86_64", "amd64", "x64", "intel")
        other_tokens = ("x86_64", "amd64", "x64", "intel") if is_arm else ("arm64", "aarch64")

        def _darwin_rank(asset: ReleaseAsset) -> tuple[int, int] | None:
            name_l = asset.name.lower()
            if name_l.endswith(".dmg"):
                ext_rank = 0
            elif name_l.endswith(".zip"):
                ext_rank = 1
            else:
                return None

            if _contains_any_token(name_l, arch_tokens):
                arch_rank = 0
            elif not _contains_any_token(name_l, other_tokens):
                arch_rank = 1
            else:
                arch_rank = 2
            return (ext_rank, arch_rank)

        ranked = [(_darwin_rank(a), idx, a) for idx, a in enumerate(candidates)]
        valid = [item for item in ranked if item[0] is not None]
        if not valid:
            return None
        valid.sort(key=lambda item: (item[0], item[1]))  # type: ignore[arg-type]
        return valid[0][2]

    if plat == "win32":
        is_arm = _contains_any_token(arch, ("arm64", "aarch64"))
        arch_tokens = ("arm64", "aarch64") if is_arm else ("x64", "amd64", "x86_64", "win64")
        other_tokens = ("x64", "amd64", "x86_64", "win64") if is_arm else ("arm64", "aarch64")

        def _win_rank(asset: ReleaseAsset) -> tuple[int, int, int] | None:
            name_l = asset.name.lower()
            if name_l.endswith(".exe"):
                ext_rank = 0
            elif name_l.endswith(".msi"):
                ext_rank = 1
            elif name_l.endswith(".zip"):
                ext_rank = 2
            else:
                return None

            # Avoid macOS archives when selecting a generic Windows zip
            if "macos" in name_l or "darwin" in name_l or "osx" in name_l:
                return None

            if _contains_any_token(name_l, arch_tokens):
                arch_rank = 0
            elif not _contains_any_token(name_l, other_tokens):
                arch_rank = 1
            else:
                arch_rank = 2

            win_hint = 0 if _contains_any_token(name_l, ("win", "windows")) else 1
            return (arch_rank, win_hint, ext_rank)

        ranked_win = [(_win_rank(a), idx, a) for idx, a in enumerate(candidates)]
        valid_win = [item for item in ranked_win if item[0] is not None]
        if not valid_win:
            return None
        valid_win.sort(key=lambda item: (item[0], item[1]))  # type: ignore[arg-type]
        return valid_win[0][2]

    return None


def format_asset_size(size_bytes: int) -> str:
    """Format asset byte size into a compact human-readable string."""
    size = max(0, int(size_bytes))
    if size <= 0:
        return ""
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    if size < 1024 * 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    return f"{size / (1024 * 1024 * 1024):.2f} GB"


def format_published_date(iso_str: str) -> str:
    """Extract YYYY-MM-DD from an ISO-8601 timestamp string if valid."""
    text = str(iso_str or "").strip()
    if not text:
        return ""
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        return text[:10] if len(text) >= 10 else text


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        cafile = Path(certifi.where())
        if cafile.is_file():
            return ssl.create_default_context(cafile=str(cafile))
    except Exception:
        pass
    return ssl.create_default_context()


def _default_open(req: urllib.request.Request, timeout: float) -> Any:
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=_build_ssl_context())
    )
    return opener.open(req, timeout=timeout)


def is_beta_version(version: str) -> bool:
    parsed = parse_semver(version)
    return parsed is not None and parsed[2][:1] == ((1, "beta"),)


def is_release_eligible(release: ReleaseInfo, current_version: str) -> bool:
    """Apply the same channel policy to network responses and saved releases."""
    parsed = parse_semver(release.version)
    if release.draft or parsed is None:
        return False
    if parsed[1] == 1:
        return not release.prerelease
    return is_beta_version(current_version) and is_beta_version(release.version)


def _header_value(headers: Any, key: str) -> str:
    if headers is None:
        return ""
    val = headers.get(key)
    if val is None:
        val = headers.get(key.lower())
    return str(val or "").strip()


def _check_via_redirect_fallback(
    *,
    current_version: str,
    latest_page_url: str,
    timeout_sec: float,
    open_fn: Callable[..., Any],
    checked_at: float,
) -> UpdateCheckResult | None:
    """Fallback when GitHub REST API is rate-limited (403/429): inspect /releases/latest redirect."""
    req = urllib.request.Request(
        latest_page_url,
        headers={
            "User-Agent": f"SubtitleOCR/{current_version}",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    try:
        with open_fn(req, timeout=timeout_sec) as resp:
            final_url = (
                resp.geturl() if hasattr(resp, "geturl") else getattr(resp, "url", "")
            ) or ""
    except Exception:
        return None

    final_url = str(final_url).strip()
    if not _is_http_url(final_url):
        return None

    parsed_url = urllib.parse.urlparse(final_url)
    match = _RELEASE_TAG_PATH_RE.search(parsed_url.path)
    if match is None:
        return None

    tag_name = urllib.parse.unquote(match.group(1)).strip()
    parsed_ver = parse_semver(tag_name)
    if parsed_ver is None or parsed_ver[1] == 0:
        # Ignore invalid tags or prerelease tags
        return UpdateCheckResult(
            status=UpdateStatus.UP_TO_DATE,
            current_version=current_version,
            checked_at=checked_at,
        )

    version = normalize_version(tag_name)
    release = ReleaseInfo(
        tag_name=tag_name,
        version=version,
        name=f"SubtitleOCR {tag_name}",
        html_url=final_url,
        body="",
    )
    status = (
        UpdateStatus.UPDATE_AVAILABLE
        if is_newer_version(release.version, current_version)
        else UpdateStatus.UP_TO_DATE
    )
    return UpdateCheckResult(
        status=status,
        current_version=current_version,
        release=release,
        checked_at=checked_at,
    )


def _format_error_message(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (403, 429):
            return "GitHub API 访问受限，请稍后再试"
        return f"GitHub 返回错误状态（HTTP {exc.code}）"
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, TimeoutError):
            return "连接 GitHub 超时，请检查网络或代理"
        if isinstance(reason, ssl.SSLError):
            return "HTTPS 安全证书校验失败"
        return "无法连接到 GitHub，请检查网络或代理"
    if isinstance(exc, TimeoutError):
        return "连接 GitHub 超时，请检查网络或代理"
    if isinstance(exc, ssl.SSLError):
        return "HTTPS 安全证书校验失败"
    if isinstance(exc, (json.JSONDecodeError, ValueError)):
        return "解析 GitHub 发布信息失败"
    return "检查更新失败，请稍后重试"


def check_for_updates(
    current_version: str = APP_VERSION,
    *,
    etag: str = "",
    cached_release: dict[str, Any] | ReleaseInfo | None = None,
    api_url: str | None = None,
    latest_page_url: str = GITHUB_LATEST_RELEASE_PAGE_URL,
    timeout_sec: float = UPDATE_CHECK_TIMEOUT_SEC,
    opener: Callable[..., Any] | None = None,
) -> UpdateCheckResult:
    """Check stable releases, also considering published betas for beta installations."""
    norm_current = normalize_version(current_version) or normalize_version(APP_VERSION)
    checked_at = time.time()
    open_fn = opener or _default_open

    cached_info: ReleaseInfo | None = None
    if isinstance(cached_release, ReleaseInfo):
        cached_info = cached_release
    elif isinstance(cached_release, dict):
        cached_info = ReleaseInfo.from_dict(cached_release)

    if cached_info is not None and not is_release_eligible(cached_info, norm_current):
        cached_info = None

    include_beta = is_beta_version(norm_current)
    if api_url is None:
        api_url = f"{GITHUB_RELEASES_API_URL}?per_page=100" if include_beta else GITHUB_LATEST_RELEASE_API_URL

    clean_etag = str(etag or "").strip()
    headers = {
        "User-Agent": f"SubtitleOCR/{norm_current}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if clean_etag and cached_info is not None:
        headers["If-None-Match"] = clean_etag

    def result(release: ReleaseInfo | None, response_etag: str, *, from_cache: bool = False) -> UpdateCheckResult:
        newer = release is not None and is_newer_version(release.version, norm_current)
        return UpdateCheckResult(
            status=UpdateStatus.UPDATE_AVAILABLE if newer else UpdateStatus.UP_TO_DATE,
            current_version=norm_current,
            release=release,
            etag=response_etag if release is not None else "",
            from_cache=from_cache,
            checked_at=checked_at,
        )

    best: ReleaseInfo | None = None
    page = 1
    deadline = time.monotonic() + timeout_sec
    timeout = timeout_sec
    url = api_url
    try:
        while True:
            req = urllib.request.Request(url, headers=headers)
            with open_fn(req, timeout=timeout) as resp:
                response_headers = getattr(resp, "headers", None)
                resp_etag = _header_value(response_headers, "ETag")
                if getattr(resp, "status", 200) == 304:
                    return result(cached_info, resp_etag or clean_etag, from_cache=True)
                payload = json.loads(resp.read().decode("utf-8"))

            if include_beta and not isinstance(payload, list):
                raise ValueError("Expected a GitHub release list")
            for item in payload if include_beta else [payload]:
                release = ReleaseInfo.from_dict(item)
                if release is None or not is_release_eligible(release, norm_current):
                    continue
                if best is None or is_newer_version(release.version, best.version):
                    best = release

            if not include_beta or 'rel="next"' not in _header_value(response_headers, "Link"):
                # A single page's ETag cannot validate the result across multiple pages.
                return result(best, resp_etag if page == 1 else "")
            headers.pop("If-None-Match", None)
            page += 1
            separator = "&" if "?" in api_url else "?"
            url = f"{api_url}{separator}page={page}"
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                raise TimeoutError()

    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            resp_etag = _header_value(exc.headers, "ETag") or clean_etag
            return result(cached_info, resp_etag, from_cache=True)

        if exc.code == 404 and not include_beta:
            return UpdateCheckResult(
                status=UpdateStatus.UP_TO_DATE,
                current_version=norm_current,
                checked_at=checked_at,
            )

        if exc.code in (403, 429):
            fallback_res = _check_via_redirect_fallback(
                current_version=norm_current,
                latest_page_url=latest_page_url,
                timeout_sec=timeout_sec,
                open_fn=open_fn,
                checked_at=checked_at,
            )
            # /latest can confirm a stable upgrade, but cannot rule out a newer beta.
            if fallback_res is not None and (
                not include_beta or fallback_res.status == UpdateStatus.UPDATE_AVAILABLE
            ):
                return fallback_res

        return UpdateCheckResult(
            status=UpdateStatus.ERROR,
            current_version=norm_current,
            error_message=_format_error_message(exc),
            checked_at=checked_at,
        )

    except Exception as exc:
        return UpdateCheckResult(
            status=UpdateStatus.ERROR,
            current_version=norm_current,
            error_message=_format_error_message(exc),
            checked_at=checked_at,
        )
