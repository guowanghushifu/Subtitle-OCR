#!/usr/bin/env python3
"""Download and SHA256-verify offline PP-OCRv6 small/medium ONNX models from RapidOCR."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import rapidocr
import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_ROOT = REPO_ROOT / "assets" / "models"

VARIANT_KEYS: dict[str, tuple[str, str, str]] = {
    "small": ("ppocrv6_small", "multi_PP-OCRv6_det_small", "multi_PP-OCRv6_rec_small"),
    "medium": ("ppocrv6_medium", "multi_PP-OCRv6_det_medium", "multi_PP-OCRv6_rec_medium"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_with_verify(
    url: str,
    dest: Path,
    expected_sha256: str | None,
    fallback_urls: list[str] | None = None,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_sha256:
        actual = sha256_file(dest)
        if actual == expected_sha256:
            print(f"[OK] Cached & verified: {dest.name} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")
            return
        print(f"[WARN] Hash mismatch for existing {dest.name}, re-downloading...")

    urls = [url, *(fallback_urls or [])]
    last_error: Exception | None = None
    for candidate in urls:
        tmp_path = dest.with_suffix(dest.suffix + ".part")
        try:
            print(f"[DL] Downloading {dest.name} from {candidate} ...")
            with requests.get(candidate, stream=True, timeout=(15, 120)) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                written = 0
                with tmp_path.open("wb") as out:
                    for chunk in resp.iter_content(chunk_size=256 * 1024):
                        if chunk:
                            out.write(chunk)
                            written += len(chunk)
                if total and written != total:
                    raise RuntimeError(f"Incomplete download: {written} != {total}")

            if expected_sha256:
                actual = sha256_file(tmp_path)
                if actual != expected_sha256:
                    raise RuntimeError(
                        f"SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
                    )

            tmp_path.replace(dest)
            print(f"[OK] Saved {dest.name} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")
            return
        except Exception as exc:
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            print(f"[WARN] Failed from {candidate}: {exc}")

    raise RuntimeError(f"Unable to download {dest.name}: {last_error}")


def resolve_ppocrv6_entries(variant: str) -> tuple[dict, dict]:
    if variant not in VARIANT_KEYS:
        raise ValueError(f"Unsupported PP-OCRv6 variant: {variant}")
    _, det_key, rec_key = VARIANT_KEYS[variant]
    yaml_path = Path(rapidocr.__file__).resolve().parent / "default_models.yaml"
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    v6_cfg = data["onnxruntime"]["PP-OCRv6"]
    return v6_cfg["det"][det_key], v6_cfg["rec"][rec_key]


def hf_mirror_for_modelscope(url: str) -> list[str]:
    prefix = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/"
    if url.startswith(prefix):
        rest = url[len(prefix) :]
        return [f"https://huggingface.co/RapidAI/RapidOCR/resolve/{rest}"]
    return []


def candidate_urls_for_model(url: str, prefer_hf: bool = False) -> list[str]:
    mirrors = hf_mirror_for_modelscope(url)
    if prefer_hf and mirrors:
        return [*mirrors, url]
    return [url, *mirrors]


def download_variant(
    variant: str, models_root: Path, prefer_hf: bool = False
) -> Path:
    subdir_name, _, _ = VARIANT_KEYS[variant]
    out_dir = models_root / subdir_name
    det_entry, rec_entry = resolve_ppocrv6_entries(variant)

    det_url = det_entry["model_dir"]
    det_sha = det_entry.get("SHA256")
    det_name = Path(det_url).name
    det_candidates = candidate_urls_for_model(det_url, prefer_hf=prefer_hf)

    rec_url = rec_entry["model_dir"]
    rec_sha = rec_entry.get("SHA256")
    rec_name = Path(rec_url).name
    rec_candidates = candidate_urls_for_model(rec_url, prefer_hf=prefer_hf)

    download_with_verify(det_candidates[0], out_dir / det_name, det_sha, det_candidates[1:])
    download_with_verify(rec_candidates[0], out_dir / rec_name, rec_sha, rec_candidates[1:])

    dict_name: str | None = None
    dict_url = rec_entry.get("dict_url")
    if dict_url:
        dict_name = Path(dict_url).name
        dict_candidates = candidate_urls_for_model(dict_url, prefer_hf=prefer_hf)
        download_with_verify(dict_candidates[0], out_dir / dict_name, None, dict_candidates[1:])

    manifest = {
        "ocr_version": "PP-OCRv6",
        "model_type": variant,
        "det": det_name,
        "det_sha256": det_sha,
        "rec": rec_name,
        "rec_sha256": rec_sha,
        "dict": dict_name,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Wrote manifest: {manifest_path}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download PP-OCRv6 small/medium ONNX models.")
    parser.add_argument(
        "--models-root",
        type=Path,
        default=DEFAULT_MODELS_ROOT,
        help="Root directory where ppocrv6_small and ppocrv6_medium folders will be created.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(VARIANT_KEYS.keys()),
        default=["small", "medium"],
        help="Model variants to download (default: small medium).",
    )
    parser.add_argument(
        "--prefer-hf",
        action="store_true",
        help="Prefer HuggingFace mirror before ModelScope (recommended for GitHub CI runners).",
    )
    args = parser.parse_args(argv)

    for variant in args.variants:
        download_variant(variant, args.models_root, prefer_hf=args.prefer_hf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
