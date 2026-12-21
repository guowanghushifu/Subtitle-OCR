# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec for SubtitleOCR (macOS .app bundle / Windows standalone exe)."""

from __future__ import annotations

import os
import posixpath
import re
import sys
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

REPO_ROOT = Path(SPECPATH).resolve().parent
with (REPO_ROOT / "pyproject.toml").open("rb") as _pyproject_file:
    _PYPROJECT_VERSION = str(tomllib.load(_pyproject_file)["project"]["version"])
APP_VERSION = (os.environ.get("APP_VERSION") or "").strip().lstrip("v") or _PYPROJECT_VERSION
_VERSION_STAGE_DIR = Path(workpath) if "workpath" in globals() else (REPO_ROOT / "build")
_VERSION_STAGE_DIR.mkdir(parents=True, exist_ok=True)
_BUNDLED_VERSION_FILE = _VERSION_STAGE_DIR / "APP_VERSION"
_BUNDLED_VERSION_FILE.write_text(f"{APP_VERSION}\n", encoding="utf-8")
SRC_DIR = REPO_ROOT / "src"
MODEL_SMALL_SRC = REPO_ROOT / "assets" / "models" / "ppocrv6_small"
MODEL_MEDIUM_SRC = REPO_ROOT / "assets" / "models" / "ppocrv6_medium"
ICON_DIR = REPO_ROOT / "assets" / "icons"
ICON_ICNS = ICON_DIR / "SubtitleOCR.icns"
ICON_ICO = ICON_DIR / "SubtitleOCR.ico"
ICON_PNG = ICON_DIR / "SubtitleOCR.png"

for model_dir in (MODEL_SMALL_SRC, MODEL_MEDIUM_SRC):
    if not (model_dir / "manifest.json").exists():
        raise FileNotFoundError(
            f"Missing bundled PP-OCRv6 models at {model_dir}. "
            "Run `uv run python scripts/download_models.py` first."
        )

if sys.platform == "darwin" and not ICON_ICNS.exists():
    raise FileNotFoundError(
        f"Missing macOS icon at {ICON_ICNS}. Run `uv run python scripts/build_icons.py` first."
    )
if sys.platform == "win32" and not ICON_ICO.exists():
    raise FileNotFoundError(
        f"Missing Windows icon at {ICON_ICO}. Run `uv run python scripts/build_icons.py` first."
    )

datas = [
    (str(MODEL_SMALL_SRC), "models/ppocrv6_small"),
    (str(MODEL_MEDIUM_SRC), "models/ppocrv6_medium"),
]
if ICON_PNG.exists():
    datas.append((str(ICON_PNG), "icons"))
if sys.platform == "win32" and ICON_ICO.exists():
    datas.append((str(ICON_ICO), "icons"))
datas += collect_data_files("rapidocr", includes=["*.yaml", "**/*.yaml"])
datas += collect_data_files("certifi")
datas.append((str(_BUNDLED_VERSION_FILE), "."))

binaries = []
if sys.platform == "win32":
    binaries += collect_dynamic_libs("onnxruntime")

hiddenimports = [
    "subtitle_ocr",
    "subtitle_ocr.__main__",
    "certifi",
    "omegaconf",
    "yaml",
    "pyclipper",
    "shapely",
    "cv2",
]
hiddenimports += collect_submodules("rapidocr")

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtDBus",
    "PySide6.QtConcurrent",
    "PySide6.QtQml",
    "PySide6.QtQmlModels",
    "PySide6.QtQmlMeta",
    "PySide6.QtQmlWorkerScript",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtVirtualKeyboard",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "tkinter",
    "setuptools",
    "pkg_resources",
    "unittest",
    "pydoc",
    "pydoc_data",
    "doctest",
    "pytest",
]

a = Analysis(
    [str(REPO_ROOT / "packaging" / "launcher.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

UNUSED_QT_FRAMEWORKS = (
    "QtPdf",
    "QtQuick",
    "QtQml",
    "QtQmlModels",
    "QtQmlMeta",
    "QtQmlWorkerScript",
    "QtOpenGL",
    "QtVirtualKeyboard",
    "QtVirtualKeyboardQml",
    "QtSvg",
)
UNUSED_QT_DLLS = frozenset(f"qt6{fw[2:].lower()}.dll" for fw in UNUSED_QT_FRAMEWORKS)
UNUSED_PYSIDE_MODULE_PREFIXES = (
    "QtDBus.",
    "QtConcurrent.",
    "QtPdf.",
    "QtQuick.",
    "QtQml",
    "QtOpenGL",
    "QtVirtualKeyboard",
    "QtSvg",
)
UNUSED_QT_PLUGIN_DIRS = (
    "PySide6/Qt/plugins/platforminputcontexts/",
    "PySide6/Qt/plugins/generic/",
    "PySide6/Qt/plugins/iconengines/",
    "PySide6/Qt/plugins/tls/",
    "PySide6/Qt/plugins/networkinformation/",
)


def _keep_toc_entry(entry: tuple[str, str, str]) -> bool:
    norm = entry[0].replace("\\", "/")
    base = posixpath.basename(norm)
    base_lower = base.lower()

    if sys.platform == "darwin" and (
        "onnxruntime/capi/libonnxruntime" in norm or base.startswith("libonnxruntime")
    ):
        return False

    if norm in UNUSED_QT_FRAMEWORKS or any(f"{fw}.framework" in norm for fw in UNUSED_QT_FRAMEWORKS):
        return False
    if base_lower in UNUSED_QT_DLLS:
        return False

    if norm.startswith("PySide6/") and norm.count("/") == 1 and base.startswith(UNUSED_PYSIDE_MODULE_PREFIXES):
        return False

    if norm.startswith(UNUSED_QT_PLUGIN_DIRS):
        return False

    if norm.startswith("PySide6/Qt/plugins/imageformats/"):
        return "qico" in base_lower or "qicns" in base_lower

    if norm.startswith("PySide6/Qt/plugins/platforms/") and "qminimal" in base_lower:
        return False

    if norm.startswith("PySide6/Qt/translations/"):
        return norm.endswith("_zh_CN.qm") or norm.endswith("_en.qm")

    return True


a.binaries = [entry for entry in a.binaries if _keep_toc_entry(entry)]
a.datas = [entry for entry in a.datas if _keep_toc_entry(entry)]

def _build_windows_version_info(version_str: str):
    if sys.platform != "win32":
        return None
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo,
        StringFileInfo,
        StringStruct,
        StringTable,
        VarFileInfo,
        VarStruct,
        VSVersionInfo,
    )

    nums = [int(n) for n in re.findall(r"\d+", version_str)]
    while len(nums) < 4:
        nums.append(0)
    ver_tuple = tuple(min(65535, n) for n in nums[:4])
    return VSVersionInfo(
        ffi=FixedFileInfo(
            filevers=ver_tuple,
            prodvers=ver_tuple,
            mask=0x3F,
            flags=0x0,
            OS=0x40004,
            fileType=0x1,
            subtype=0x0,
            date=(0, 0),
        ),
        kids=[
            StringFileInfo(
                [
                    StringTable(
                        "040904B0",
                        [
                            StringStruct("CompanyName", "SubtitleOCR"),
                            StringStruct("FileDescription", "SubtitleOCR - Video Hard Subtitle OCR Tool"),
                            StringStruct("FileVersion", version_str),
                            StringStruct("InternalName", "SubtitleOCR"),
                            StringStruct("OriginalFilename", "SubtitleOCR.exe"),
                            StringStruct("ProductName", "SubtitleOCR"),
                            StringStruct("ProductVersion", version_str),
                        ],
                    )
                ]
            ),
            VarFileInfo([VarStruct("Translation", [1033, 1200])]),
        ],
    )


WINDOWS_BUNDLE_MODE = (os.environ.get("WINDOWS_BUNDLE_MODE") or "onefile").strip().lower()
WINDOWS_ONEFILE = sys.platform == "win32" and WINDOWS_BUNDLE_MODE != "onedir"
WINDOWS_EXE_NAME = (os.environ.get("WINDOWS_EXE_NAME") or "SubtitleOCR").strip() or "SubtitleOCR"
_WIN_VERSION_INFO = _build_windows_version_info(APP_VERSION) if sys.platform == "win32" else None

pyz = PYZ(a.pure)

if WINDOWS_ONEFILE:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name=WINDOWS_EXE_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=str(ICON_ICO),
        version=_WIN_VERSION_INFO,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="SubtitleOCR",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=str(ICON_ICO) if sys.platform == "win32" else None,
        version=_WIN_VERSION_INFO,
    )

    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="SubtitleOCR",
    )

    if sys.platform == "darwin":
        app = BUNDLE(
            coll,
            name="SubtitleOCR.app",
            icon=str(ICON_ICNS),
            bundle_identifier="com.subtitleocr.app",
            info_plist={
                "CFBundleName": "SubtitleOCR",
                "CFBundleDisplayName": "SubtitleOCR",
                "CFBundleShortVersionString": APP_VERSION,
                "CFBundleVersion": APP_VERSION,
                "NSHighResolutionCapable": True,
                "LSMinimumSystemVersion": "13.0",
            },
        )
