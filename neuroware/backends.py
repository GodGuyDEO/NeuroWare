"""Runtime and backend enumeration for NeuroWare.

``probe`` answers "what hardware is present". This module answers the question that
actually matters for planning: **what can we drive?**

A GPU is only useful if some runtime can talk to it. That depends on the API surface
the driver exposes (Vulkan, OpenCL, DirectML, Metal) and on which runtimes are
installed. Old and odd silicon is usually excluded by one of those two, not by its
compute capability, so we enumerate both.

Everything here degrades to ``present: False`` with a reason rather than raising.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import shutil
import sys
from typing import Any

# ---------------------------------------------------------------------------
# OpenCL
# ---------------------------------------------------------------------------

# Values from the Khronos OpenCL-Headers CL/cl.h (verified, not guessed).
_CL_PLATFORM_VERSION = 0x0901
_CL_PLATFORM_NAME = 0x0902
_CL_DEVICE_TYPE = 0x1000
_CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
_CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
_CL_DEVICE_NAME = 0x102B
_CL_DEVICE_VENDOR = 0x102C
_CL_DEVICE_VERSION = 0x102F
_CL_DEVICE_OPENCL_C_VERSION = 0x103D
_CL_DEVICE_EXTENSIONS = 0x1030

_CL_DEVICE_TYPE_ALL = 0xFFFFFFFF

_CL_TYPE_NAMES = {
    1: "DEFAULT",
    2: "CPU",
    4: "GPU",
    8: "ACCELERATOR",
    16: "CUSTOM",
}


def _load_opencl() -> Any | None:
    for candidate in (
        r"C:\Windows\System32\OpenCL.dll",
        r"C:\Windows\SysWOW64\OpenCL.dll",
    ):
        if os.path.exists(candidate):
            try:
                return ctypes.WinDLL(candidate)
            except OSError:
                continue
    try:
        return ctypes.WinDLL("OpenCL.dll")
    except OSError:
        return None


def _bind_opencl(lib: Any) -> None:
    """Set argtypes/restype once; the OpenCL headers use 32-bit enums and 64-bit sizes."""
    lib.clGetPlatformIDs.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)
    ]
    lib.clGetPlatformIDs.restype = ctypes.c_int
    lib.clGetPlatformInfo.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.clGetPlatformInfo.restype = ctypes.c_int
    lib.clGetDeviceIDs.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.clGetDeviceIDs.restype = ctypes.c_int
    lib.clGetDeviceInfo.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.clGetDeviceInfo.restype = ctypes.c_int


def _cl_string(lib: Any, fn: Any, obj: Any, param: int) -> str | None:
    size = ctypes.c_size_t(0)
    rc = fn(obj, param, 0, None, ctypes.byref(size))
    if rc != 0 or size.value == 0:
        return None
    buf = ctypes.create_string_buffer(size.value)
    rc = fn(obj, param, size.value, buf, None)
    if rc != 0:
        return None
    return buf.value.decode("utf-8", "replace").strip("\x00").strip()


def _cl_value(lib: Any, fn: Any, obj: Any, param: int, ctype: Any) -> Any:
    value = ctype(0)
    rc = fn(obj, param, ctypes.sizeof(value), ctypes.byref(value), None)
    return value.value if rc == 0 else None


def _opencl_device(lib: Any, dev: Any) -> dict[str, Any]:
    dtype = _cl_value(lib, lib.clGetDeviceInfo, dev, _CL_DEVICE_TYPE, ctypes.c_uint64) or 0
    mem = _cl_value(lib, lib.clGetDeviceInfo, dev, _CL_DEVICE_GLOBAL_MEM_SIZE, ctypes.c_uint64) or 0
    return {
        "name": _cl_string(lib, lib.clGetDeviceInfo, dev, _CL_DEVICE_NAME),
        "vendor": _cl_string(lib, lib.clGetDeviceInfo, dev, _CL_DEVICE_VENDOR),
        "device_version": _cl_string(lib, lib.clGetDeviceInfo, dev, _CL_DEVICE_VERSION),
        "opencl_c_version": _cl_string(lib, lib.clGetDeviceInfo, dev, _CL_DEVICE_OPENCL_C_VERSION),
        "extensions": _cl_string(lib, lib.clGetDeviceInfo, dev, _CL_DEVICE_EXTENSIONS),
        "type": _CL_TYPE_NAMES.get(dtype, f"UNKNOWN({dtype})"),
        "compute_units": _cl_value(lib, lib.clGetDeviceInfo, dev, _CL_DEVICE_MAX_COMPUTE_UNITS, ctypes.c_uint32),
        "global_mem_gb": round(mem / 1024**3, 2),
    }


def opencl_info() -> dict[str, Any]:
    if sys.platform != "win32":
        try:
            from .linux_probe import opencl_info_linux

            return opencl_info_linux()
        except Exception as exc:  # noqa: BLE001 - probe must never raise
            return {"present": False, "reason": f"linux-probe-error: {exc}"}
    lib = _load_opencl()
    if lib is None:
        return {"present": False, "reason": "OpenCL.dll not found"}

    try:
        _bind_opencl(lib)

        n_platforms = ctypes.c_uint32(0)
        rc = lib.clGetPlatformIDs(0, None, ctypes.byref(n_platforms))
        if rc != 0 or n_platforms.value == 0:
            return {
                "present": True,
                "platforms": [],
                "reason": f"clGetPlatformIDs rc={rc} (driver present, no platform)",
            }

        platforms_array = (ctypes.c_void_p * n_platforms.value)()
        lib.clGetPlatformIDs(n_platforms.value, platforms_array, None)

        platforms: list[dict[str, Any]] = []
        for platform in platforms_array:
            n_devices = ctypes.c_uint32(0)
            rc = lib.clGetDeviceIDs(
                platform, _CL_DEVICE_TYPE_ALL, 0, None, ctypes.byref(n_devices)
            )
            devices: list[dict[str, Any]] = []
            if rc == 0 and n_devices.value:
                devices_array = (ctypes.c_void_p * n_devices.value)()
                lib.clGetDeviceIDs(
                    platform, _CL_DEVICE_TYPE_ALL, n_devices.value, devices_array, None
                )
                for dev in devices_array:
                    devices.append(_opencl_device(lib, dev))

            platforms.append(
                {
                    "name": _cl_string(lib, lib.clGetPlatformInfo, platform, _CL_PLATFORM_NAME),
                    "version": _cl_string(lib, lib.clGetPlatformInfo, platform, _CL_PLATFORM_VERSION),
                    "devices": devices,
                }
            )

        return {"present": True, "platforms": platforms}
    except Exception as exc:  # noqa: BLE001 - probe must never raise
        return {"present": True, "reason": f"probe error: {exc}"}


# ---------------------------------------------------------------------------
# DirectML (Windows)
# ---------------------------------------------------------------------------


def directml_info() -> dict[str, Any]:
    """Report DirectML availability.

    DirectML ships as ``directml.dll``. Its presence is necessary but not sufficient:
    the real test is whether a D3D12 device with the required feature level can be
    created. We report presence and leave the device test to the runtime.
    """
    if sys.platform != "win32":
        return {"present": False, "reason": "windows-only"}

    paths = [
        r"C:\Windows\System32\directml.dll",
        r"C:\Windows\SysWOW64\directml.dll",
    ]
    found = [p for p in paths if os.path.exists(p)]
    d3d12 = os.path.exists(r"C:\Windows\System32\d3d12.dll")
    return {
        "present": bool(found),
        "path": found[0] if found else None,
        "d3d12_present": d3d12,
        "note": "presence is necessary, not sufficient; D3D12 device creation is the real test",
    }


def metal_info() -> dict[str, Any]:
    if sys.platform != "darwin":
        return {"present": False, "reason": "macos-only"}
    framework = "/System/Library/Frameworks/Metal.framework"
    return {"present": os.path.exists(framework), "path": framework if os.path.exists(framework) else None}


# ---------------------------------------------------------------------------
# Installed runtimes
# ---------------------------------------------------------------------------


def _local_bin_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")


def _find_binary(names: tuple[str, ...]) -> str | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    local = _local_bin_dir()
    if os.path.isdir(local):
        for name in names:
            candidate = os.path.join(local, name)
            if os.path.exists(candidate):
                return candidate
    return None


def runtime_info() -> dict[str, Any]:
    """Enumerate runtimes NeuroWare can drive, and Python packages we can shell out to."""
    binaries = {
        "llama-cli": _find_binary(("llama-cli.exe", "llama-cli")),
        "llama-server": _find_binary(("llama-server.exe", "llama-server")),
        "ollama": _find_binary(("ollama",)),
    }

    packages: dict[str, bool] = {}
    for module in ("onnxruntime", "torch", "tinygrad", "executorch", "llama_cpp"):
        try:
            packages[module] = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            packages[module] = False

    return {
        **binaries,
        "python": sys.executable,
        "packages": packages,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def backend_info() -> dict[str, Any]:
    """Full runtime/backend inventory. Never raises."""
    result: dict[str, Any] = {"schema": "neuroware.backends/1"}
    for key, fn in (
        ("opencl", opencl_info),
        ("directml", directml_info),
        ("metal", metal_info),
        ("runtimes", runtime_info),
    ):
        try:
            result[key] = fn()
        except Exception as exc:  # noqa: BLE001
            result[key] = {"error": str(exc)}
    return result


if __name__ == "__main__":  # pragma: no cover
    import json

    print(json.dumps(backend_info(), indent=2))
