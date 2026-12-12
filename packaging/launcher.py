"""PyInstaller entry launcher preserving top-level package context for subtitle_ocr."""

from subtitle_ocr.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
