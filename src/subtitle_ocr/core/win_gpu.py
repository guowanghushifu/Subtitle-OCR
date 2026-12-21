"""Windows DXGI GPU enumeration and cross-platform system memory utilities."""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from functools import lru_cache

GPU_DEVICE_AUTO = -1

_DXGI_ADAPTER_FLAG_SOFTWARE = 0x2
_DXGI_ERROR_NOT_FOUND = -2005270526  # 0x887A0002 as signed 32-bit HRESULT

_VENDOR_NAMES: dict[int, str] = {
    0x10DE: "NVIDIA",
    0x1002: "AMD",
    0x8086: "Intel",
    0x5143: "Qualcomm",
    0x4D4F: "Qualcomm",
    0x1414: "Microsoft",
}

_IGPU_NAME_HINTS: tuple[str, ...] = (
    "uhd graphics",
    "iris",
    "hd graphics",
    "radeon(tm) graphics",
    "radeon graphics",
    "vega 3",
    "vega 6",
    "vega 7",
    "vega 8",
    "vega 10",
    "vega 11",
    "610m",
    "660m",
    "680m",
    "740m",
    "760m",
    "780m",
    "860m",
    "880m",
    "890m",
    "adreno",
)

_DISCRETE_NAME_HINTS: tuple[str, ...] = (
    "geforce",
    "rtx",
    "gtx",
    "quadro",
    "tesla",
    "radeon rx",
    "radeon pro",
    "radeon vii",
    "arc a",
    "arc b",
    "arc pro",
)


@dataclass(frozen=True, slots=True)
class GpuAdapterInfo:
    """Hardware GPU adapter discovered via Windows DXGI (matches DirectML/D3D11VA device_id)."""

    device_id: int
    name: str
    vendor_id: int
    device_pci_id: int
    dedicated_vram_bytes: int
    shared_memory_bytes: int
    subsys_id: int = 0
    revision: int = 0
    output_count: int = 0
    is_software: bool = False
    is_discrete: bool = False

    @property
    def vendor_name(self) -> str:
        return _VENDOR_NAMES.get(self.vendor_id, f"0x{self.vendor_id:04X}")

    @property
    def kind_label(self) -> str:
        return "独显" if self.is_discrete else "核显"

    @property
    def vram_gb(self) -> float:
        return self.dedicated_vram_bytes / float(1024**3)

    @property
    def effective_memory_bytes(self) -> int:
        if self.is_discrete and self.dedicated_vram_bytes > 0:
            return self.dedicated_vram_bytes
        return max(self.dedicated_vram_bytes, self.shared_memory_bytes)

    def display_label(self) -> str:
        if self.is_discrete and self.dedicated_vram_bytes >= 512 * 1024 * 1024:
            return f"GPU {self.device_id}: {self.name}（{self.kind_label} · {self.vram_gb:.1f} GB）"
        return f"GPU {self.device_id}: {self.name}（{self.kind_label}）"


def classify_discrete_gpu(
    vendor_id: int,
    name: str,
    dedicated_vram_bytes: int,
    *,
    is_software: bool = False,
) -> bool:
    """Classify whether a hardware DXGI adapter is a discrete GPU vs integrated GPU."""
    if is_software:
        return False
    lower = (name or "").strip().lower()
    if any(hint in lower for hint in _DISCRETE_NAME_HINTS):
        return True
    if any(hint in lower for hint in _IGPU_NAME_HINTS):
        return False
    # NVIDIA Windows GPUs are discrete whenever dedicated VRAM is reported.
    if vendor_id == 0x10DE and dedicated_vram_bytes >= 512 * 1024 * 1024:
        return True
    # Integrated GPUs typically report 128 MiB - 2 GiB UMA/dedicated memory.
    return dedicated_vram_bytes > 2 * 1024 * 1024 * 1024


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def get_total_ram_bytes() -> int:
    """Return total physical RAM in bytes on Windows, macOS, and Linux, or 0 when unavailable."""
    if sys.platform == "win32":
        try:
            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                status = _MEMORYSTATUSEX()
                status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
                if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    return int(status.ullTotalPhys)
        except Exception:
            return 0
        return 0

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except (AttributeError, OSError, ValueError):
        pass
    return 0


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _LUID(ctypes.Structure):
    _fields_ = [
        ("LowPart", ctypes.c_uint32),
        ("HighPart", ctypes.c_int32),
    ]


class _DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint32),
        ("DeviceId", ctypes.c_uint32),
        ("SubSysId", ctypes.c_uint32),
        ("Revision", ctypes.c_uint32),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", ctypes.c_uint32),
    ]


_IID_IDXGIFactory1 = _GUID(
    0x770AAE78,
    0xF26F,
    0x4DBA,
    (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
)


def _com_vtable_fn(obj_ptr: ctypes.c_void_p, index: int, restype: type, *argtypes: type):
    vtable = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return proto(vtable[index])


def _com_release(obj_ptr: ctypes.c_void_p) -> None:
    if obj_ptr and obj_ptr.value:
        try:
            release = _com_vtable_fn(obj_ptr, 2, ctypes.c_uint32)
            release(obj_ptr)
        except Exception:
            pass


def _enumerate_dxgi_adapters_raw() -> list[GpuAdapterInfo]:
    """Enumerate DXGI adapters via dxgi.dll CreateDXGIFactory1 -> EnumAdapters1."""
    if sys.platform != "win32":
        return []
    try:
        dxgi = ctypes.WinDLL("dxgi")
    except OSError:
        return []

    create_factory = dxgi.CreateDXGIFactory1
    create_factory.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    create_factory.restype = ctypes.c_int32

    factory_ptr = ctypes.c_void_p()
    hr = create_factory(ctypes.byref(_IID_IDXGIFactory1), ctypes.byref(factory_ptr))
    if hr < 0 or not factory_ptr.value:
        return []

    adapters: list[GpuAdapterInfo] = []
    try:
        enum_adapters1 = _com_vtable_fn(
            factory_ptr,
            12,  # IDXGIFactory1::EnumAdapters1
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        )
        idx = 0
        while idx < 32:
            adapter_ptr = ctypes.c_void_p()
            hr_enum = enum_adapters1(factory_ptr, idx, ctypes.byref(adapter_ptr))
            if hr_enum == _DXGI_ERROR_NOT_FOUND or hr_enum < 0 or not adapter_ptr.value:
                break
            try:
                get_desc1 = _com_vtable_fn(
                    adapter_ptr,
                    10,  # IDXGIAdapter1::GetDesc1
                    ctypes.c_int32,
                    ctypes.POINTER(_DXGI_ADAPTER_DESC1),
                )
                desc = _DXGI_ADAPTER_DESC1()
                if get_desc1(adapter_ptr, ctypes.byref(desc)) >= 0:
                    name = str(desc.Description).strip()
                    vendor_id = int(desc.VendorId)
                    device_pci_id = int(desc.DeviceId)
                    subsys_id = int(desc.SubSysId)
                    revision = int(desc.Revision)
                    dedicated = int(desc.DedicatedVideoMemory)
                    shared = int(desc.SharedSystemMemory)
                    flags = int(desc.Flags)
                    is_sw = bool(flags & _DXGI_ADAPTER_FLAG_SOFTWARE) or (vendor_id == 0x1414)
                    is_disc = classify_discrete_gpu(
                        vendor_id,
                        name,
                        dedicated,
                        is_software=is_sw,
                    )
                    output_count = 0
                    try:
                        enum_outputs = _com_vtable_fn(
                            adapter_ptr,
                            7,  # IDXGIAdapter::EnumOutputs
                            ctypes.c_int32,
                            ctypes.c_uint32,
                            ctypes.POINTER(ctypes.c_void_p),
                        )
                        while output_count < 16:
                            out_ptr = ctypes.c_void_p()
                            hr_out = enum_outputs(adapter_ptr, output_count, ctypes.byref(out_ptr))
                            if hr_out < 0 or not out_ptr.value:
                                break
                            _com_release(out_ptr)
                            output_count += 1
                    except Exception:
                        output_count = 0

                    adapters.append(
                        GpuAdapterInfo(
                            device_id=idx,
                            name=name or f"GPU {idx}",
                            vendor_id=vendor_id,
                            device_pci_id=device_pci_id,
                            dedicated_vram_bytes=dedicated,
                            shared_memory_bytes=shared,
                            subsys_id=subsys_id,
                            revision=revision,
                            output_count=output_count,
                            is_software=is_sw,
                            is_discrete=is_disc,
                        )
                    )
            finally:
                _com_release(adapter_ptr)
            idx += 1
    finally:
        _com_release(factory_ptr)

    return adapters


def deduplicate_adapters(adapters: list[GpuAdapterInfo]) -> list[GpuAdapterInfo]:
    """Filter out Indirect Display Driver proxy clones sharing the same physical GPU signature."""
    seen_sigs: set[tuple[int, int, int, int, int, str]] = set()
    unique: list[GpuAdapterInfo] = []
    for adapter in adapters:
        sig = (
            adapter.vendor_id,
            adapter.device_pci_id,
            adapter.subsys_id,
            adapter.revision,
            adapter.dedicated_vram_bytes,
            adapter.name.lower(),
        )
        if sig in seen_sigs and adapter.output_count == 0:
            continue
        seen_sigs.add(sig)
        unique.append(adapter)
    return unique


@lru_cache(maxsize=1)
def enumerate_windows_gpus(*, include_software: bool = False) -> tuple[GpuAdapterInfo, ...]:
    """Return cached Windows DXGI GPU adapters (hardware-only and deduplicated by default)."""
    raw = _enumerate_dxgi_adapters_raw()
    if include_software:
        return tuple(raw)
    hw = [
        a
        for a in raw
        if not a.is_software
        and a.vendor_id != 0
        and (a.dedicated_vram_bytes > 0 or a.shared_memory_bytes > 0)
    ]
    return tuple(deduplicate_adapters(hw))


def clear_windows_gpu_cache() -> None:
    """Clear cached GPU enumeration (useful in tests)."""
    enumerate_windows_gpus.cache_clear()


def resolve_windows_gpu_order(
    preferred_device_id: int = GPU_DEVICE_AUTO,
    adapters: tuple[GpuAdapterInfo, ...] | list[GpuAdapterInfo] | None = None,
) -> list[GpuAdapterInfo]:
    """Order hardware GPUs: explicit preference first, else discrete GPUs before integrated GPUs.

    On hybrid systems (e.g. Intel/AMD iGPU + NVIDIA/AMD dGPU), automatic selection tries
    the highest-VRAM discrete GPU first and falls back to integrated GPUs transparently.
    On integrated-only systems, the integrated GPU is selected directly.
    """
    hw_adapters = list(
        enumerate_windows_gpus(include_software=False) if adapters is None else adapters
    )
    hw_adapters = [a for a in hw_adapters if not a.is_software]
    if not hw_adapters:
        return []

    def _auto_rank(a: GpuAdapterInfo) -> tuple[int, int, int, int]:
        # Higher discrete flag, higher dedicated VRAM, higher shared memory, lower index.
        return (
            1 if a.is_discrete else 0,
            a.dedicated_vram_bytes,
            a.shared_memory_bytes,
            -a.device_id,
        )

    ranked = sorted(hw_adapters, key=_auto_rank, reverse=True)
    if preferred_device_id >= 0:
        matched = [a for a in ranked if a.device_id == preferred_device_id]
        others = [a for a in ranked if a.device_id != preferred_device_id]
        if matched:
            return [*matched, *others]
    return ranked


def get_preferred_windows_gpu(
    preferred_device_id: int = GPU_DEVICE_AUTO,
    adapters: tuple[GpuAdapterInfo, ...] | list[GpuAdapterInfo] | None = None,
) -> GpuAdapterInfo | None:
    """Return the top-priority Windows hardware GPU adapter, or None if unavailable."""
    ordered = resolve_windows_gpu_order(preferred_device_id=preferred_device_id, adapters=adapters)
    return ordered[0] if ordered else None


def is_windows_gpu_available() -> bool:
    """Return True when at least one hardware DXGI GPU adapter is available on Windows."""
    if sys.platform != "win32":
        return False
    return bool(enumerate_windows_gpus(include_software=False))
