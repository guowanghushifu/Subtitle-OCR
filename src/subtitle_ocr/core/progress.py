"""Estimated shares of OCR work, excluding optional batch ROI detection."""

SCAN_END = 0.55
SUPPLEMENT_END = 0.59
STAGE2_START = 0.60
STAGE3_START = 0.88
FUSION_END = 0.97
TIMING_START = 0.98
OUTPUT_START = 0.99
NO_SUBTITLES = "识别结束，所选区域内未发现字幕"


def result_summary(count: int, pending: int) -> str:
    """Describe the exportable entries separately from candidates for review."""
    if count:
        review = f"，另有 {pending} 条待核对" if pending else ""
        return f"识别完成（{count} 条字幕{review}）"
    if pending:
        return f"未提取到符合条件的字幕，另有 {pending} 条待核对"
    return "未提取到符合条件的字幕"


def fraction(start: float, end: float, done: int, total: int) -> float:
    """Map completed units to a bounded interval, including its exact endpoint."""
    if done >= total:
        return end
    return start + (end - start) * max(0, done) / total
