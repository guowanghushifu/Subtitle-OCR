"""Real-time HDR (PQ / HLG) to SDR tone mapping for PySide6 video frames."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtMultimedia

_HDR_REF_WHITE_NITS = 203.0
_HDR_PEAK_NITS = 1000.0
_MOBIUS_KNEE = 0.55
_SRGB_LUT_MAX_INDEX = 8191

_SUPPORTED_HDR_TRANSFERS = frozenset({"smpte2084", "arib-std-b67"})


def _build_pq_to_linear_lut() -> np.ndarray:
    """Build 256-entry LUT from 8-bit PQ code value to linear luminance / 203 nits."""
    v = np.arange(256, dtype=np.float64) / 255.0
    m1 = 2610.0 / 16384.0
    m2 = (2523.0 / 4096.0) * 128.0
    c1 = 3424.0 / 4096.0
    c2 = (2413.0 / 4096.0) * 32.0
    c3 = (2392.0 / 4096.0) * 32.0

    vp = np.power(v, 1.0 / m2)
    num = np.maximum(vp - c1, 0.0)
    den = np.maximum(c2 - c3 * vp, 1e-12)
    nits = 10000.0 * np.power(num / den, 1.0 / m1)
    return (nits / _HDR_REF_WHITE_NITS).astype(np.float32)


def _build_hlg_to_linear_lut() -> np.ndarray:
    """Build 256-entry LUT from 8-bit HLG code value to linear luminance / 203 nits."""
    v = np.arange(256, dtype=np.float64) / 255.0
    a = 0.17883277
    b = 0.28466892
    c = 0.55991073

    e_lin = np.where(
        v <= 0.5,
        (v * v) / 3.0,
        (np.exp((v - c) / a) + b) / 12.0,
    )
    nits = 1000.0 * np.power(np.clip(e_lin, 0.0, 1.0), 1.2)
    return (nits / _HDR_REF_WHITE_NITS).astype(np.float32)


def _build_srgb_lut() -> np.ndarray:
    """Build 8192-entry LUT mapping linear [0.0, 1.0] to 8-bit sRGB."""
    g = np.linspace(0.0, 1.0, _SRGB_LUT_MAX_INDEX + 1, dtype=np.float64)
    srgb = np.where(
        g <= 0.0031308,
        12.92 * g,
        1.055 * np.power(np.maximum(g, 0.0), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def _make_yuv_to_rgb_matrix(kr: float, kb: float, full_range: bool) -> np.ndarray:
    """Return a 3x4 float32 cv2.transform matrix converting (Y, U, V) uint8 to RGB."""
    kg = 1.0 - kr - kb
    if full_range:
        cy = 1.0
        cu_scale = 1.0
        cv_scale = 1.0
        y_off = 0.0
    else:
        cy = 255.0 / 219.0
        cu_scale = 255.0 / 224.0
        cv_scale = 255.0 / 224.0
        y_off = 16.0

    rv = 2.0 * (1.0 - kr) * cv_scale
    gu = -2.0 * kb * (1.0 - kb) / kg * cu_scale
    gv = -2.0 * kr * (1.0 - kr) / kg * cv_scale
    bu = 2.0 * (1.0 - kb) * cu_scale

    return np.array(
        [
            [cy, 0.0, rv, -cy * y_off - 128.0 * rv],
            [cy, gu, gv, -cy * y_off - 128.0 * (gu + gv)],
            [cy, bu, 0.0, -cy * y_off - 128.0 * bu],
        ],
        dtype=np.float32,
    )


_PQ_TO_LIN = _build_pq_to_linear_lut()
_HLG_TO_LIN = _build_hlg_to_linear_lut()
_SRGB_LUT = _build_srgb_lut()

_M_BT2020_TO_BT709 = np.array(
    [
        [1.660491, -0.587641, -0.072850],
        [-0.124550, 1.132900, -0.008349],
        [-0.018151, -0.100579, 1.118730],
    ],
    dtype=np.float32,
)

_YUV_MATRICES: dict[tuple[bool, bool], np.ndarray] = {
    (True, False): _make_yuv_to_rgb_matrix(0.2627, 0.0593, full_range=False),
    (True, True): _make_yuv_to_rgb_matrix(0.2627, 0.0593, full_range=True),
    (False, False): _make_yuv_to_rgb_matrix(0.2126, 0.0722, full_range=False),
    (False, True): _make_yuv_to_rgb_matrix(0.2126, 0.0722, full_range=True),
}


def resolve_hdr_transfer(
    fmt: QtMultimedia.QVideoFrameFormat,
    fallback_transfer: str = "",
) -> str | None:
    """Resolve HDR transfer identifier ('smpte2084' / 'arib-std-b67') or None for SDR."""
    ct = fmt.colorTransfer()
    if ct == QtMultimedia.QVideoFrameFormat.ColorTransfer.ColorTransfer_ST2084:
        return "smpte2084"
    if ct == QtMultimedia.QVideoFrameFormat.ColorTransfer.ColorTransfer_STD_B67:
        return "arib-std-b67"
    if ct == QtMultimedia.QVideoFrameFormat.ColorTransfer.ColorTransfer_Unknown:
        fb = (fallback_transfer or "").strip().lower()
        if fb in _SUPPORTED_HDR_TRANSFERS:
            return fb
    return None


def is_hdr_video_frame(
    frame: QtMultimedia.QVideoFrame,
    fallback_transfer: str = "",
) -> bool:
    """Return True if ``frame`` carries HDR PQ/HLG content."""
    if not frame.isValid():
        return False
    return resolve_hdr_transfer(frame.surfaceFormat(), fallback_transfer) is not None


def tonemap_yuv_planes_to_rgb(
    y8: np.ndarray,
    u8: np.ndarray,
    v8: np.ndarray,
    *,
    transfer: str,
    bt2020: bool = True,
    full_range: bool = False,
) -> np.ndarray:
    """Convert 8-bit Y, U, V planes in HDR PQ/HLG space to tone-mapped sRGB uint8 RGB."""
    yuv = cv2.merge((y8, u8, v8))
    yuv_matrix = _YUV_MATRICES[(bool(bt2020), bool(full_range))]
    rgb_enc = cv2.transform(yuv, yuv_matrix)

    lin_lut = _PQ_TO_LIN if transfer == "smpte2084" else _HLG_TO_LIN
    lin = lin_lut[rgb_enc]

    if bt2020:
        lin = cv2.transform(lin, _M_BT2020_TO_BT709)
        np.maximum(lin, 0.0, out=lin)

    # C1 Mobius highlight rolloff: identity below knee (~112 nits), smooth compression to 1.0 at peak
    j = _MOBIUS_KNEE
    peak = _HDR_PEAK_NITS / _HDR_REF_WHITE_NITS
    r = 1.0 - j
    u_span = peak - j
    k = 1.0 - r / u_span
    u = np.maximum(lin - j, 0.0)
    rolled = j + (r * u) / (r + u * k)
    mapped = np.where(lin <= j, lin, np.minimum(rolled, 1.0))

    idx = np.clip((mapped * float(_SRGB_LUT_MAX_INDEX)).astype(np.int32), 0, _SRGB_LUT_MAX_INDEX)
    return np.ascontiguousarray(_SRGB_LUT[idx], dtype=np.uint8)


def _plane_uint8_rows(
    frame: QtMultimedia.QVideoFrame,
    plane: int,
    rows: int,
    min_row_bytes: int,
) -> np.ndarray | None:
    """Return a 2D uint8 view (rows, stride) for a mapped plane, or None if invalid."""
    if plane >= frame.planeCount():
        return None
    stride = frame.bytesPerLine(plane)
    if stride < min_row_bytes or rows <= 0:
        return None
    bits = frame.bits(plane)
    buf = np.frombuffer(bits, dtype=np.uint8)
    needed = (rows - 1) * stride + min_row_bytes
    if buf.size < needed:
        return None
    if buf.size >= rows * stride:
        return buf[: rows * stride].reshape((rows, stride))
    # Last row may lack trailing padding bytes
    padded = np.empty((rows, stride), dtype=np.uint8)
    full_rows = buf.size // stride
    if full_rows > 0:
        padded[:full_rows, :] = buf[: full_rows * stride].reshape((full_rows, stride))
    rem = buf.size - full_rows * stride
    if full_rows < rows and rem >= min_row_bytes:
        padded[full_rows, :rem] = buf[full_rows * stride :]
    return padded


def _resize_or_copy(plane: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    if plane.shape == (out_h, out_w):
        return np.ascontiguousarray(plane, dtype=np.uint8)
    return cv2.resize(plane, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def _extract_yuv8_planes(
    frame: QtMultimedia.QVideoFrame,
    max_width: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract owned 8-bit (Y, U, V) arrays resized to target preview size while mapped."""
    w = frame.width()
    h = frame.height()
    if w <= 0 or h <= 0:
        return None

    if max_width is not None and w > max_width:
        out_w = max_width
        out_h = max(2, int(round(h * max_width / w)))
    else:
        out_w = w
        out_h = h

    uv_w = (w + 1) // 2
    uv_h = (h + 1) // 2
    pre_decimate = w >= out_w * 2 and h >= out_h * 2
    pf = frame.pixelFormat()
    pf_enum = QtMultimedia.QVideoFrameFormat.PixelFormat

    if pf in (pf_enum.Format_P010, pf_enum.Format_P016):
        y_rows = _plane_uint8_rows(frame, 0, h, w * 2)
        uv_rows = _plane_uint8_rows(frame, 1, uv_h, uv_w * 4)
        if y_rows is None or uv_rows is None:
            return None
        y_view = y_rows[:h:2, 1 : w * 2 : 4] if pre_decimate else y_rows[:h, 1 : w * 2 : 2]
        u_view = uv_rows[:uv_h, 1 : uv_w * 4 : 4]
        v_view = uv_rows[:uv_h, 3 : uv_w * 4 : 4]

    elif pf == pf_enum.Format_YUV420P10:
        y_rows = _plane_uint8_rows(frame, 0, h, w * 2)
        u_rows = _plane_uint8_rows(frame, 1, uv_h, uv_w * 2)
        v_rows = _plane_uint8_rows(frame, 2, uv_h, uv_w * 2)
        if y_rows is None or u_rows is None or v_rows is None:
            return None
        y_s = y_rows[:h:2, : w * 2] if pre_decimate else y_rows[:h, : w * 2]
        y16 = np.ascontiguousarray(y_s).view(np.uint16)
        if pre_decimate:
            y16 = y16[:, ::2]
        u16 = np.ascontiguousarray(u_rows[:uv_h, : uv_w * 2]).view(np.uint16)
        v16 = np.ascontiguousarray(v_rows[:uv_h, : uv_w * 2]).view(np.uint16)
        y_view = np.clip(y16 >> 2, 0, 255).astype(np.uint8)
        u_view = np.clip(u16 >> 2, 0, 255).astype(np.uint8)
        v_view = np.clip(v16 >> 2, 0, 255).astype(np.uint8)

    elif pf in (pf_enum.Format_NV12, pf_enum.Format_NV21):
        y_rows = _plane_uint8_rows(frame, 0, h, w)
        uv_rows = _plane_uint8_rows(frame, 1, uv_h, uv_w * 2)
        if y_rows is None or uv_rows is None:
            return None
        y_view = y_rows[:h:2, :w:2] if pre_decimate else y_rows[:h, :w]
        c0 = uv_rows[:uv_h, 0 : uv_w * 2 : 2]
        c1 = uv_rows[:uv_h, 1 : uv_w * 2 : 2]
        if pf == pf_enum.Format_NV12:
            u_view, v_view = c0, c1
        else:
            u_view, v_view = c1, c0

    elif pf in (pf_enum.Format_YUV420P, pf_enum.Format_YV12):
        y_rows = _plane_uint8_rows(frame, 0, h, w)
        p1_rows = _plane_uint8_rows(frame, 1, uv_h, uv_w)
        p2_rows = _plane_uint8_rows(frame, 2, uv_h, uv_w)
        if y_rows is None or p1_rows is None or p2_rows is None:
            return None
        y_view = y_rows[:h:2, :w:2] if pre_decimate else y_rows[:h, :w]
        p1 = p1_rows[:uv_h, :uv_w]
        p2 = p2_rows[:uv_h, :uv_w]
        if pf == pf_enum.Format_YUV420P:
            u_view, v_view = p1, p2
        else:
            u_view, v_view = p2, p1

    else:
        return None

    return (
        _resize_or_copy(y_view, out_w, out_h),
        _resize_or_copy(u_view, out_w, out_h),
        _resize_or_copy(v_view, out_w, out_h),
    )


def convert_hdr_video_frame_to_rgb(
    frame: QtMultimedia.QVideoFrame,
    *,
    fallback_transfer: str = "",
    max_width: int | None = 1280,
) -> np.ndarray | None:
    """Map an HDR QVideoFrame, extract YUV planes, and return tone-mapped sRGB uint8 RGB."""
    if not frame.isValid():
        return None

    fmt = frame.surfaceFormat()
    transfer = resolve_hdr_transfer(fmt, fallback_transfer)
    if transfer is None:
        return None

    if not frame.map(QtMultimedia.QVideoFrame.MapMode.ReadOnly):
        return None
    try:
        planes = _extract_yuv8_planes(frame, max_width=max_width)
    finally:
        frame.unmap()

    if planes is None:
        return None

    y8, u8, v8 = planes
    cs = fmt.colorSpace()
    bt2020 = cs in (
        QtMultimedia.QVideoFrameFormat.ColorSpace.ColorSpace_BT2020,
        QtMultimedia.QVideoFrameFormat.ColorSpace.ColorSpace_Undefined,
    )
    full_range = fmt.colorRange() == QtMultimedia.QVideoFrameFormat.ColorRange.ColorRange_Full

    rgb = tonemap_yuv_planes_to_rgb(
        y8,
        u8,
        v8,
        transfer=transfer,
        bt2020=bt2020,
        full_range=full_range,
    )

    if fmt.scanLineDirection() == QtMultimedia.QVideoFrameFormat.Direction.BottomToTop:
        rgb = cv2.flip(rgb, 0)

    total_rot = (int(fmt.rotation().value) + int(frame.rotation().value)) % 360
    if total_rot == 90:
        rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
    elif total_rot == 180:
        rgb = cv2.rotate(rgb, cv2.ROTATE_180)
    elif total_rot == 270:
        rgb = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if bool(fmt.isMirrored()) ^ bool(frame.mirrored()):
        rgb = cv2.flip(rgb, 1)

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def rgb_to_qimage(rgb: np.ndarray) -> QtGui.QImage:
    """Convert an HxWx3 uint8 RGB array to an owning Format_RGB888 QImage."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    return QtGui.QImage(
        arr.data,
        w,
        h,
        w * 3,
        QtGui.QImage.Format.Format_RGB888,
    ).copy()


def presentation_size_for_frame(frame: QtMultimedia.QVideoFrame) -> QtCore.QSizeF:
    """Return display dimensions for ``frame``, accounting for viewport and rotation."""
    fmt = frame.surfaceFormat()
    vp_size = fmt.viewport().size()
    base = vp_size if vp_size.isValid() and not vp_size.isEmpty() else frame.size()
    w = float(base.width())
    h = float(base.height())
    total_rot = (int(fmt.rotation().value) + int(frame.rotation().value)) % 360
    if total_rot in (90, 270):
        w, h = h, w
    return QtCore.QSizeF(w, h)
