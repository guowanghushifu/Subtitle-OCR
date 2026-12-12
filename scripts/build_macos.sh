#!/usr/bin/env bash
set -euo pipefail

CREATE_DMG=true
for arg in "$@"; do
  case "$arg" in
    --no-dmg)
      CREATE_DMG=false
      ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -f "assets/models/ppocrv6_small/manifest.json" || ! -f "assets/models/ppocrv6_medium/manifest.json" ]]; then
  echo "[INFO] Bundled models missing, downloading PP-OCRv6 small & medium..."
  uv run python scripts/download_models.py
fi

if [[ -n "${APP_VERSION:-}" ]]; then
  APP_VERSION="${APP_VERSION#v}"
else
  APP_VERSION="$(uv run --offline python -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')"
fi
export APP_VERSION
echo "[INFO] Building SubtitleOCR v${APP_VERSION} (SubtitleOCR.app) with PyInstaller..."
export PYINSTALLER_CONFIG_DIR="${PYINSTALLER_CONFIG_DIR:-$ROOT_DIR/build/.pyinstaller}"
uv run --offline pyinstaller --noconfirm packaging/subtitle_ocr.spec

APP_PATH="$ROOT_DIR/dist/SubtitleOCR.app"
DMG_PATH="$ROOT_DIR/dist/SubtitleOCR-v${APP_VERSION}-macOS-arm64.dmg"
ICON_ICNS="$ROOT_DIR/assets/icons/SubtitleOCR.icns"

if [[ ! -d "$APP_PATH" ]]; then
  echo "[ERROR] Expected bundle not found: $APP_PATH" >&2
  exit 1
fi

echo "[INFO] Stripping local symbols from Mach-O extensions and shared libraries..."
while IFS= read -r -d '' bin; do
  strip -x "$bin" 2>/dev/null || true
  codesign --force --sign - "$bin" >/dev/null 2>&1
done < <(find "$APP_PATH/Contents/Frameworks" -path '*.framework' -prune -o -type f \( -name '*.so' -o -name '*.dylib' \) -print0)

echo "[INFO] Re-signing and verifying app bundle..."
codesign --force --deep --sign - "$APP_PATH"
codesign --verify --deep --strict "$APP_PATH"

echo "[INFO] Running frozen bundle self-check..."
"$APP_PATH/Contents/MacOS/SubtitleOCR" --self-check

if [[ "$CREATE_DMG" == "false" ]]; then
  echo "[OK] Built macOS app (--no-dmg):"
  echo "  - $APP_PATH"
  exit 0
fi

WORK_DIR="$(mktemp -d)"
STAGING_DIR="$WORK_DIR/staging"
RW_DMG="$WORK_DIR/SubtitleOCR-rw.dmg"
MOUNT_DIR="$WORK_DIR/mnt"
mkdir -p "$STAGING_DIR" "$MOUNT_DIR"

cleanup() {
  if mount | grep -Fq " on $MOUNT_DIR "; then
    hdiutil detach "$MOUNT_DIR" -force -quiet || true
  fi
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

cp -R "$APP_PATH" "$STAGING_DIR/"
ln -s /Applications "$STAGING_DIR/Applications"

rm -f "$DMG_PATH"
echo "[INFO] Creating DMG image: $DMG_PATH"

run_hdiutil() {
  local attempt=1
  local max_attempts=3
  while true; do
    if hdiutil "$@"; then
      return 0
    fi
    if (( attempt >= max_attempts )); then
      return 1
    fi
    echo "[WARN] hdiutil $1 failed (attempt ${attempt}/${max_attempts}), retrying in 2s..." >&2
    attempt=$((attempt + 1))
    sleep 2
  done
}

if [[ -f "$ICON_ICNS" ]]; then
  cp "$ICON_ICNS" "$STAGING_DIR/.VolumeIcon.icns"
  run_hdiutil create -volname "SubtitleOCR" -srcfolder "$STAGING_DIR" -fs HFS+ -ov -format UDRW "$RW_DMG" >/dev/null
  run_hdiutil attach -readwrite -noverify -noautoopen -nobrowse -mountpoint "$MOUNT_DIR" "$RW_DMG" >/dev/null

  if command -v SetFile >/dev/null 2>&1; then
    SetFile -a C "$MOUNT_DIR"
    SetFile -a V "$MOUNT_DIR/.VolumeIcon.icns" || true
  else
    python3 - "$MOUNT_DIR" <<'PY'
import ctypes
import sys

libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
path = sys.argv[1].encode("utf-8")
attr = b"com.apple.FinderInfo"
buf = ctypes.create_string_buffer(32)
rc = libc.getxattr(path, attr, buf, 32, 0, 0)
data = bytearray(buf.raw if rc == 32 else b"\x00" * 32)
data[8] |= 0x04  # kHasCustomIcon
if libc.setxattr(path, attr, bytes(data), 32, 0, 0) != 0:
    raise RuntimeError(f"Failed to set com.apple.FinderInfo on {sys.argv[1]}")
PY
  fi

  rm -rf "$MOUNT_DIR/.fseventsd" "$MOUNT_DIR/.Trashes" 2>/dev/null || true
  sync

  detached=false
  for _ in 1 2 3 4 5; do
    if hdiutil detach "$MOUNT_DIR" -quiet 2>/dev/null; then
      detached=true
      break
    fi
    sleep 1
  done
  if [[ "$detached" == "false" ]]; then
    hdiutil detach "$MOUNT_DIR" -force -quiet
  fi

  run_hdiutil convert "$RW_DMG" -format UDZO -imagekey zlib-level=9 -ov -o "$DMG_PATH" >/dev/null
else
  run_hdiutil create -volname "SubtitleOCR" -srcfolder "$STAGING_DIR" -ov -format UDZO "$DMG_PATH"
fi

echo "[OK] Built macOS artifacts:"
echo "  - $APP_PATH"
echo "  - $DMG_PATH"
