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
RW_DMG="$WORK_DIR/SubtitleOCR-rw.dmg"
MOUNT_DIR="$WORK_DIR/mnt"
mkdir -p "$MOUNT_DIR"

cleanup() {
  if mount | grep -Fq " on $MOUNT_DIR "; then
    hdiutil detach "$MOUNT_DIR" -force -quiet || true
  fi
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

run_hdiutil() {
  local subcmd="${1:-hdiutil}"
  local attempt=1
  local max_attempts=5
  local out=""
  local rc=0
  while true; do
    set +e
    out="$(hdiutil "$@" 2>&1)"
    rc=$?
    set -e
    if (( rc == 0 )); then
      return 0
    fi
    echo "[WARN] hdiutil ${subcmd} failed (attempt ${attempt}/${max_attempts}, exit=${rc}): ${out}" >&2
    if (( attempt >= max_attempts )); then
      return "$rc"
    fi
    local delay=$(( attempt * 2 ))
    attempt=$(( attempt + 1 ))
    sleep "$delay"
  done
}

set_custom_volume_icon_attr() {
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
}

APP_SIZE_MB="$(du -sm "$APP_PATH" | awk '{print $1}')"
DMG_SIZE_MB=$(( APP_SIZE_MB + 128 ))
if (( DMG_SIZE_MB < 200 )); then
  DMG_SIZE_MB=200
fi

rm -f "$DMG_PATH"
echo "[INFO] Creating blank ${DMG_SIZE_MB}MB HFS+ UDRW image: $RW_DMG"
run_hdiutil create -size "${DMG_SIZE_MB}m" -fs HFS+ -volname "SubtitleOCR" -ov -type UDIF "$RW_DMG"

echo "[INFO] Attaching UDRW image to $MOUNT_DIR..."
run_hdiutil attach -readwrite -noverify -noautoopen -nobrowse -mountpoint "$MOUNT_DIR" "$RW_DMG"

echo "[INFO] Disabling Spotlight indexing on mounted volume..."
touch "$MOUNT_DIR/.metadata_never_index" 2>/dev/null || true
mdutil -i off "$MOUNT_DIR" >/dev/null 2>&1 || true

echo "[INFO] Copying SubtitleOCR.app and creating Applications symlink..."
cp -R "$APP_PATH" "$MOUNT_DIR/"
ln -s /Applications "$MOUNT_DIR/Applications"

if [[ -f "$ICON_ICNS" ]]; then
  echo "[INFO] Applying volume icon..."
  cp "$ICON_ICNS" "$MOUNT_DIR/.VolumeIcon.icns"
  if command -v SetFile >/dev/null 2>&1; then
    if ! SetFile -a C "$MOUNT_DIR" 2>/dev/null; then
      echo "[WARN] SetFile failed on $MOUNT_DIR, falling back to setxattr..." >&2
      set_custom_volume_icon_attr
    fi
    SetFile -a V "$MOUNT_DIR/.VolumeIcon.icns" >/dev/null 2>&1 || true
  else
    set_custom_volume_icon_attr
  fi
fi

rm -rf "$MOUNT_DIR/.fseventsd" "$MOUNT_DIR/.Trashes" 2>/dev/null || true
sync
sleep 1

echo "[INFO] Detaching UDRW volume..."
detached=false
for attempt in 1 2 3 4 5; do
  set +e
  detach_out="$(hdiutil detach "$MOUNT_DIR" 2>&1)"
  detach_rc=$?
  set -e
  if (( detach_rc == 0 )); then
    detached=true
    break
  fi
  echo "[WARN] hdiutil detach failed (attempt ${attempt}/5, exit=${detach_rc}): ${detach_out}" >&2
  sleep $(( attempt * 2 ))
done
if [[ "$detached" == "false" ]]; then
  echo "[WARN] Gentle detach timed out, trying forced detach with retries..." >&2
  run_hdiutil detach "$MOUNT_DIR" -force
fi

# Give diskimagesiod time to release locks on $RW_DMG before convert.
sleep 2

echo "[INFO] Converting to compressed UDZO DMG: $DMG_PATH"
run_hdiutil convert "$RW_DMG" -format UDZO -imagekey zlib-level=9 -ov -o "$DMG_PATH"

if [[ ! -s "$DMG_PATH" ]]; then
  echo "[ERROR] Expected DMG was not created or is empty: $DMG_PATH" >&2
  exit 1
fi

echo "[OK] Built macOS artifacts:"
echo "  - $APP_PATH"
echo "  - $DMG_PATH"
