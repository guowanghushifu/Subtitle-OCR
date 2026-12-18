"""Development opt-in shared by GUI, batch, replay and command-line runs."""

import os


def v4_enabled() -> bool:
    return os.environ.get("SUBTITLE_OCR_PIPELINE", "").lower() == "v4"
