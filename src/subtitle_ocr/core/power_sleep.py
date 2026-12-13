"""Cross-platform display and idle system sleep inhibition during active video playback."""

from __future__ import annotations

import ctypes
import sys
from typing import Any

_CF_STRING_ENCODING_UTF8 = 0x08000100
_IOPM_ASSERTION_LEVEL_ON = 255
_IOPM_ASSERTION_TYPE_DISPLAY_SLEEP = b"PreventUserIdleDisplaySleep"

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002


def _load_macos_iokit() -> tuple[Any, Any] | None:
    """Load CoreFoundation and IOKit frameworks with explicit C signatures."""
    try:
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cf.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease.restype = None

        iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        iokit.IOPMAssertionCreateWithName.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        iokit.IOPMAssertionCreateWithName.restype = ctypes.c_int
        iokit.IOPMAssertionRelease.argtypes = [ctypes.c_uint32]
        iokit.IOPMAssertionRelease.restype = ctypes.c_int
        return cf, iokit
    except (OSError, AttributeError):
        return None


def _load_win32_kernel32() -> Any | None:
    """Load Windows kernel32 SetThreadExecutionState entry point if available."""
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        kernel32 = windll.kernel32
        kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
        kernel32.SetThreadExecutionState.restype = ctypes.c_uint32
        return kernel32
    except (OSError, AttributeError):
        return None


class DisplaySleepInhibitor:
    """Keeps the display awake while active and restores OS power saving on release."""

    def __init__(
        self,
        reason: str = "SubtitleOCR video playback",
        platform_name: str | None = None,
    ) -> None:
        cleaned = (reason.strip() or "SubtitleOCR video playback")
        # Apple IOPMAssertionCreateWithName requires assertion name <= 128 bytes.
        self._reason_bytes = (
            cleaned.encode("utf-8")[:128].decode("utf-8", errors="ignore").encode("utf-8")
        )
        self._platform = platform_name if platform_name is not None else sys.platform
        self._active = False
        self._macos_assertion_id: int | None = None

    @property
    def is_active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> bool:
        if active:
            return self.acquire()
        self.release()
        return False

    def acquire(self) -> bool:
        if self._active:
            return True

        try:
            if self._platform == "darwin":
                loaded = _load_macos_iokit()
                if loaded is None:
                    return False
                cf, iokit = loaded
                atype = None
                aname = None
                try:
                    atype = cf.CFStringCreateWithCString(
                        None, _IOPM_ASSERTION_TYPE_DISPLAY_SLEEP, _CF_STRING_ENCODING_UTF8
                    )
                    aname = cf.CFStringCreateWithCString(
                        None, self._reason_bytes, _CF_STRING_ENCODING_UTF8
                    )
                    if not atype or not aname:
                        return False
                    assertion_id = ctypes.c_uint32(0)
                    ret = iokit.IOPMAssertionCreateWithName(
                        atype,
                        _IOPM_ASSERTION_LEVEL_ON,
                        aname,
                        ctypes.byref(assertion_id),
                    )
                    if ret == 0:
                        self._macos_assertion_id = int(assertion_id.value)
                        self._active = True
                        return True
                    return False
                finally:
                    if atype:
                        cf.CFRelease(atype)
                    if aname:
                        cf.CFRelease(aname)

            if self._platform == "win32":
                kernel32 = _load_win32_kernel32()
                if kernel32 is None:
                    return False
                res = kernel32.SetThreadExecutionState(
                    _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED
                )
                if res:
                    self._active = True
                    return True
                return False
        except Exception:
            return False

        return False

    def release(self) -> None:
        if not self._active:
            return
        aid = self._macos_assertion_id
        self._macos_assertion_id = None
        self._active = False

        try:
            if self._platform == "darwin" and aid is not None:
                loaded = _load_macos_iokit()
                if loaded is not None:
                    _, iokit = loaded
                    iokit.IOPMAssertionRelease(aid)
            elif self._platform == "win32":
                kernel32 = _load_win32_kernel32()
                if kernel32 is not None:
                    kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
        except Exception:
            pass

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass
