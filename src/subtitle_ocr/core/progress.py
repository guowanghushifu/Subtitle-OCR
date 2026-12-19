"""Estimated shares of OCR work, excluding optional batch ROI detection."""

SCAN_END = 0.55
SUPPLEMENT_END = 0.59
STAGE2_START = 0.60
STAGE3_START = 0.88
FUSION_END = 0.97
TIMING_START = 0.98
OUTPUT_START = 0.99


def fraction(start: float, end: float, done: int, total: int) -> float:
    """Map completed units to a bounded interval, including its exact endpoint."""
    if done >= total:
        return end
    return start + (end - start) * max(0, done) / total
