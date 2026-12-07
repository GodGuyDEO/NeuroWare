"""Linux / POSIX sensing for NeuroWare.

The shipped profiler is Windows-only: GPU enumeration goes through WMI,
Vulkan through ``C:\\Windows\\System32\\vulkan-1.dll``, OpenCL through
``OpenCL.dll``. On a POSIX host every one of those paths returns "absent", so
the planner cannot see the machine it is running on.

This module fills the same slots from POSIX sources:

  * CPU name and core counts      -> /proc/cpuinfo, os.cpu_count()
  * SIMD feature flags            -> /proc/cpuinfo ``flags`` (measured, not inferred)
  * RAM total / available         -> /proc/meminfo  (probe.py already does this)
  * NVIDIA GPUs                   -> nvidia-smi --query-gpu=...   (measured)
  * Vulkan instance + devices     -> libvulkan.so.1 via ctypes     (measured)
  * OpenCL platforms + devices    -> libOpenCL.so.1 via ctypes     (measured)

Everything degrades to a dict with ``present: False`` and a reason rather than
raising - the probe contract is unchanged.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
from typing import Any

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _run(cmd: list[str], timeout: float = 15.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            errors="replace", shell=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _read_proc_cpuinfo() -> dict[str, Any]:
    """Parse /proc/cpuinfo once; never raises."""
    info: dict[str, Any] = {"name": None, "cores": 0, "threads": 0, "flags": set()}
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return info

    names: list[str] = []
    flags: set[str] = set()
    physical_ids: set[str] = set()
    core_ids: set[tuple[str, str]] = set()

    for block in text.split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                fields[key.strip()] = value.strip()
        if not fields:
            continue
        if fields.get("model name"):
            names.append(fields["model name"])
        if fields.get("flags"):
            flags.update(fields["flags"].split())
        # Count physical cores as distinct (physical id, core id) pairs.
        pid = fields.get("physical id")
        cid = fields.get("core id")
        if pid is not None and cid is not None:
            physical_ids.add(pid)
            core_ids.add((pid, cid))

    info["name"] = names[0] if names else None
    info["threads"] = len(names) or (os.cpu_count() or 0)
    info["cores"] = len(core_ids) or len(physical_ids) or 0
    info["flags"] = flags
    return info


def _simd_from_flags(flags: set[str]) -> dict[str, Any]:
    """CPU feature support read straight from the kernel, not inferred."""
    return {
        "avx": "avx" in flags,
        "avx2": "avx2" in flags,
        "avx512": any(f.startswith("avx512") for f in flags),
        "fma": "fma" in flags,
        "source": "cpuinfo-flags",
    }


def cpu_info_linux() -> dict[str, Any]:
    parsed = _read_proc_cpuinfo()
    name = parsed["name"] or "unknown"
    cores = parsed["cores"] or max(1, (parsed["threads"] or (os.cpu_count() or 4)) // 2)
    feats = _simd_from_flags(parsed["flags"]) if parsed["flags"] else {
        "avx": False, "avx2": False, "avx512": False, "fma": False,
        "source": "unknown",
    }
    clock = 0
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", encoding="utf-8") as fh:
            clock = int(fh.read().strip()) // 1000
    except (OSError, ValueError):
        pass
    return {
        "name": name,
        "cores": cores,
        "threads": parsed["threads"] or (os.cpu_count() or 0),
        "max_clock_mhz": clock,
        **feats,
    }


# ---------------------------------------------------------------------------
# NVIDIA via nvidia-smi
# ---------------------------------------------------------------------------


def _parse_nvidia_smi(text: str) -> list[dict[str, Any]]:
    """Parse ``--format=csv,noheader,nounits`` output.

    Accepts both the 4-field form (compute_cap,name,memory.total,driver_version)
    and the 5-field form that also carries ``memory.free``.
    """
    gpus: list[dict[str, Any]] = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        entry: dict[str, Any] = {
            "index": len(gpus),
            "compute_capability": parts[0] if parts[0] and parts[0] != "[N/A]" else None,
            "name": parts[1] or "unknown",
            "vram_mb": None,
            "vram_free_mb": None,
            "driver_version": parts[-1] if len(parts) > 3 else None,
        }
        try:
            entry["vram_mb"] = int(float(parts[2]))
        except ValueError:
            pass
        # In the 5-field form memory.free is parts[3]; in the old 4-field form
        # parts[3] is the driver string, which parses as no number at all.
        try:
            entry["vram_free_mb"] = int(float(parts[3]))
        except ValueError:
            pass
        gpus.append(entry)
    return gpus


def nvidia_gpus() -> list[dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = _run([
        exe,
        "--query-gpu=compute_cap,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return []
    return _parse_nvidia_smi(out)


# ---------------------------------------------------------------------------
# Vulkan via libvulkan
# ---------------------------------------------------------------------------

_VK_APPLICATION_INFO = 1
_VK_INSTANCE_CREATE_INFO = 2


class _VkApplicationInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
        ("pApplicationName", ctypes.c_char_p), ("applicationVersion", ctypes.c_uint32),
        ("pEngineName", ctypes.c_char_p), ("engineVersion", ctypes.c_uint32),
        ("apiVersion", ctypes.c_uint32),
    ]


class _VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("pApplicationInfo", ctypes.POINTER(_VkApplicationInfo)),
        ("enabledLayerCount", ctypes.c_uint32), ("ppEnabledLayerNames", ctypes.c_void_p),
        ("enabledExtensionCount", ctypes.c_uint32), ("ppEnabledExtensionNames", ctypes.c_void_p),
    ]


_VK_DEVICE_TYPE_PHYSICAL = {
    1: "INTEGRATED_GPU",
    2: "DISCRETE_GPU",
    3: "VIRTUAL_GPU",
    4: "CPU",
}

# Only a real GPU can serve as an accelerator. A CPU/Virtual device (llvmpipe,
# swiftshader, lavapipe) reports the *loader's* version and would otherwise win
# a max() over apiVersion, because software drivers are newer than hardware ones.
_VK_DEVICE_TYPE_RANK = {2: 0, 1: 1, 3: 2, 4: 3}


class _VkPhysicalDeviceProperties(ctypes.Structure):
    _fields_ = [
        ("apiVersion", ctypes.c_uint32), ("driverVersion", ctypes.c_uint32),
        ("vendorID", ctypes.c_uint32), ("deviceID", ctypes.c_uint32),
        ("deviceType", ctypes.c_int), ("deviceName", ctypes.c_char * 256),
        ("_pad", ctypes.c_byte * 1024),
    ]


def _vk_version(value: int) -> str:
    return f"{(value >> 22) & 0x7F}.{(value >> 12) & 0x3FF}.{value & 0xFFF}"


def _load_vulkan() -> Any | None:
    for name in ("libvulkan.so.1", "libvulkan.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


_VK_VERSION_1_2 = (1 << 22) | (2 << 12)

_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000
_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES = 1000181000
_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES = 1000181002

# Declared in full so the ctypes offsets match the driver's struct layout.
_VK_V11_FEATURE_NAMES = (
    "storageBuffer16BitAccess", "uniformAndStorageBuffer16BitAccess",
    "storagePushConstant16", "storageInputOutput16", "multiview",
    "multiviewGeometryShader", "multiviewTessellationShader",
    "variablePointersStorageBuffer", "variablePointers", "protectedMemory",
    "samplerYcbcrConversion", "shaderDrawParameters",
)
_VK_V12_FEATURE_NAMES = (
    "samplerMirrorClampToEdge", "drawIndirectCount", "storageBuffer8BitAccess",
    "uniformAndStorageBuffer8BitAccess", "storagePushConstant8",
    "shaderBufferInt64Atomics", "shaderSharedInt64Atomics", "shaderFloat16",
    "shaderInt8", "uniformBufferStandardLayout", "shaderOutputViewportIndex",
    "shaderOutputLayer",
)


class _VkPhysicalDeviceVulkan11Features(ctypes.Structure):
    _fields_ = ([("sType", ctypes.c_int), ("pNext", ctypes.c_void_p)]
                + [(n, ctypes.c_int32) for n in _VK_V11_FEATURE_NAMES]
                + [("_pad", ctypes.c_int32 * 16)])


class _VkPhysicalDeviceVulkan12Features(ctypes.Structure):
    _fields_ = ([("sType", ctypes.c_int), ("pNext", ctypes.c_void_p)]
                + [(n, ctypes.c_int32) for n in _VK_V12_FEATURE_NAMES]
                + [("_pad", ctypes.c_int32 * 16)])


class _VkPhysicalDeviceFeatures2(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                ("_pad", ctypes.c_byte * 2048)]


class _VkExtensionProperties(ctypes.Structure):
    _fields_ = [("extensionName", ctypes.c_char * 256), ("specVersion", ctypes.c_uint32)]


# Extensions that decide which compute functions a Vulkan device can serve.
_VK_RELEVANT_EXTENSIONS = (
    "VK_KHR_shader_float16_int8",
    "VK_KHR_16bit_storage",
    "VK_KHR_8bit_storage",
    "VK_KHR_shader_float_controls",
    "VK_EXT_shader_explicit_arithmetic_types",
    "VK_KHR_shader_dot_product",
    "VK_KHR_cooperative_matrix",
    "VK_KHR_get_physical_device_properties2",
    "VK_EXT_descriptor_indexing",
    "VK_KHR_maintenance4",
    "VK_KHR_shader_float64",
    "VK_KHR_shader_int64",
)


def _vk_create_instance(dll: Any, api_version: int) -> tuple[int, Any]:
    """Create a Vulkan instance. Returns ``(rc, instance)``."""
    app = _VkApplicationInfo()
    app.sType = _VK_APPLICATION_INFO
    app.pApplicationName = b"NeuroWare"
    app.pEngineName = b"NeuroWare"
    app.apiVersion = api_version

    create_info = _VkInstanceCreateInfo()
    create_info.sType = _VK_INSTANCE_CREATE_INFO
    create_info.pApplicationInfo = ctypes.pointer(app)

    dll.vkCreateInstance.argtypes = [
        ctypes.POINTER(_VkInstanceCreateInfo), ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    dll.vkCreateInstance.restype = ctypes.c_int
    instance = ctypes.c_void_p()
    rc = dll.vkCreateInstance(ctypes.byref(create_info), None, ctypes.byref(instance))
    return rc, instance


def _vk_device_extensions(dll: Any, device: Any) -> dict[str, Any]:
    """Enumerate device extensions; keep only the ones that matter for compute."""
    dll.vkEnumerateDeviceExtensionProperties.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
    ]
    dll.vkEnumerateDeviceExtensionProperties.restype = ctypes.c_int
    count = ctypes.c_uint32(0)
    rc = dll.vkEnumerateDeviceExtensionProperties(device, None, ctypes.byref(count), None)
    if rc != 0 or count.value == 0:
        return {"count": 0, "relevant": []}
    array = (_VkExtensionProperties * count.value)()
    rc = dll.vkEnumerateDeviceExtensionProperties(device, None, ctypes.byref(count), array)
    if rc != 0:
        return {"count": 0, "relevant": []}
    names = [e.extensionName.decode("utf-8", "replace") for e in array]
    return {
        "count": len(names),
        "relevant": [n for n in names if n in _VK_RELEVANT_EXTENSIONS],
    }


def _vk_device_features(dll: Any, device: Any) -> tuple[dict[str, bool], bool]:
    """Read VkPhysicalDeviceVulkan11/12Features through the pNext chain.

    Returns ``(features, filled)``. ``filled`` is False when the loader left the
    chain zeroed - measured on NVIDIA 555.58.02, which fills Vulkan11Features but
    not Vulkan12Features. Callers must treat an unfilled chain as absent, not as
    "every feature is unsupported".
    """
    v11 = _VkPhysicalDeviceVulkan11Features()
    v12 = _VkPhysicalDeviceVulkan12Features()
    v11.sType = _VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES
    v12.sType = _VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
    v12.pNext = None
    v11.pNext = ctypes.cast(ctypes.pointer(v12), ctypes.c_void_p)

    features2 = _VkPhysicalDeviceFeatures2()
    features2.sType = _VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
    features2.pNext = ctypes.cast(ctypes.pointer(v11), ctypes.c_void_p)

    get_features2 = getattr(dll, "vkGetPhysicalDeviceFeatures2", None) or getattr(
        dll, "vkGetPhysicalDeviceFeatures2KHR", None
    )
    if get_features2 is None:
        return {}, False
    get_features2.argtypes = [ctypes.c_void_p, ctypes.POINTER(_VkPhysicalDeviceFeatures2)]
    get_features2.restype = ctypes.c_int
    get_features2(device, ctypes.byref(features2))

    values = {name: bool(getattr(v11, name)) for name in _VK_V11_FEATURE_NAMES}
    values.update({name: bool(getattr(v12, name)) for name in _VK_V12_FEATURE_NAMES})
    filled = any(values.values())
    return values, filled


def vulkan_info_linux() -> dict[str, Any]:
    dll = _load_vulkan()
    if dll is None:
        return {"present": False, "usable": False, "reason": "libvulkan.so not found"}
    try:
        # 1.2 first: VkPhysicalDeviceVulkan11/12Features in the pNext chain are
        # only filled for an instance created at >= 1.2 (measured on NVIDIA
        # 555.58.02). Fall back to 1.0 on older loaders.
        instance = None
        instance_api = None
        rc = -1
        for api_version in (_VK_VERSION_1_2, 1 << 22):
            rc, candidate = _vk_create_instance(dll, api_version)
            if rc == 0 and candidate.value:
                instance = candidate
                instance_api = api_version
                break
        if instance is None:
            return {
                "present": True, "usable": False,
                "reason": f"vkCreateInstance failed (rc={rc})",
            }

        count = ctypes.c_uint32(0)
        dll.vkEnumeratePhysicalDevices.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
        ]
        dll.vkEnumeratePhysicalDevices.restype = ctypes.c_int
        dll.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
        if count.value == 0:
            return {"present": True, "usable": False, "reason": "no physical devices"}

        array = (ctypes.c_void_p * count.value)()
        dll.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), array)
        dll.vkGetPhysicalDeviceProperties.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_VkPhysicalDeviceProperties),
        ]
        dll.vkGetPhysicalDeviceProperties.restype = None

        props = _VkPhysicalDeviceProperties()
        devices = []
        for i in range(count.value):
            dll.vkGetPhysicalDeviceProperties(array[i], ctypes.byref(props))
            entry: dict[str, Any] = {
                "index": i,
                "name": props.deviceName.decode("utf-8", "replace"),
                "api_version": _vk_version(props.apiVersion),
                "device_type": props.deviceType,
                "device_type_name": _VK_DEVICE_TYPE_PHYSICAL.get(
                    props.deviceType, f"UNKNOWN({props.deviceType})"
                ),
                "vendor_id": props.vendorID,
            }
            extensions = _vk_device_extensions(dll, array[i])
            entry["extension_count"] = extensions["count"]
            entry["extensions"] = extensions["relevant"]
            if instance_api is not None and instance_api >= _VK_VERSION_1_2:
                features, filled = _vk_device_features(dll, array[i])
                entry["features"] = features
                entry["features_filled"] = filled
            devices.append(entry)

        # Prefer a real GPU; among those, the highest apiVersion. Never let a
        # software rasteriser win on version alone.
        def _rank(d: dict[str, Any]) -> tuple[int, tuple[int, ...]]:
            return (
                _VK_DEVICE_TYPE_RANK.get(d["device_type"], 9),
                tuple(-int(x) for x in d["api_version"].split(".")),
            )

        gpu_devices = [d for d in devices if d["device_type"] in (1, 2)]
        pool = gpu_devices or devices
        best = min(pool, key=_rank)
        api = tuple(int(x) for x in best["api_version"].split("."))
        usable = api >= (1, 2, 0)
        result: dict[str, Any] = {
            "present": True,
            "usable": usable,
            "version": best["api_version"],
            "instance_version": _vk_version(instance_api) if instance_api else None,
            "devices": devices,
            "reason": None if usable else "llama.cpp Vulkan backend requires >= 1.2",
        }
        if gpu_devices:
            result["gpu_devices"] = gpu_devices
        return result
    except Exception as exc:  # noqa: BLE001 - probe must never raise
        return {"present": True, "usable": False, "reason": f"probe error: {exc}"}


# ---------------------------------------------------------------------------
# OpenCL via libOpenCL
# ---------------------------------------------------------------------------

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

_CL_TYPE_NAMES = {1: "DEFAULT", 2: "CPU", 4: "GPU", 8: "ACCELERATOR", 16: "CUSTOM"}


def _load_opencl() -> Any | None:
    for name in ("libOpenCL.so.1", "libOpenCL.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _bind_opencl(lib: Any) -> None:
    lib.clGetPlatformIDs.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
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


def _cl_string(fn: Any, obj: Any, param: int) -> str | None:
    size = ctypes.c_size_t(0)
    if fn(obj, param, 0, None, ctypes.byref(size)) != 0 or size.value == 0:
        return None
    buf = ctypes.create_string_buffer(size.value)
    if fn(obj, param, size.value, buf, None) != 0:
        return None
    return buf.value.decode("utf-8", "replace").strip("\x00").strip()


def _cl_value(fn: Any, obj: Any, param: int, ctype: Any) -> Any:
    value = ctype(0)
    if fn(obj, param, ctypes.sizeof(value), ctypes.byref(value), None) != 0:
        return None
    return value.value


def opencl_info_linux() -> dict[str, Any]:
    lib = _load_opencl()
    if lib is None:
        return {"present": False, "reason": "libOpenCL.so not found"}
    try:
        _bind_opencl(lib)
        n_platforms = ctypes.c_uint32(0)
        rc = lib.clGetPlatformIDs(0, None, ctypes.byref(n_platforms))
        if rc != 0 or n_platforms.value == 0:
            return {
                "present": True, "platforms": [],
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
                dev_array = (ctypes.c_void_p * n_devices.value)()
                lib.clGetDeviceIDs(platform, _CL_DEVICE_TYPE_ALL, n_devices.value, dev_array, None)
                for index, dev in enumerate(dev_array):
                    dtype = _cl_value(lib.clGetDeviceInfo, dev, _CL_DEVICE_TYPE, ctypes.c_uint64) or 0
                    mem = _cl_value(lib.clGetDeviceInfo, dev, _CL_DEVICE_GLOBAL_MEM_SIZE, ctypes.c_uint64) or 0
                    devices.append({
                        "index": index,
                        "name": _cl_string(lib.clGetDeviceInfo, dev, _CL_DEVICE_NAME),
                        "vendor": _cl_string(lib.clGetDeviceInfo, dev, _CL_DEVICE_VENDOR),
                        "device_version": _cl_string(lib.clGetDeviceInfo, dev, _CL_DEVICE_VERSION),
                        "opencl_c_version": _cl_string(lib.clGetDeviceInfo, dev, _CL_DEVICE_OPENCL_C_VERSION),
                        "extensions": _cl_string(lib.clGetDeviceInfo, dev, _CL_DEVICE_EXTENSIONS),
                        "type": _CL_TYPE_NAMES.get(dtype, f"UNKNOWN({dtype})"),
                        "compute_units": _cl_value(
                            lib.clGetDeviceInfo, dev, _CL_DEVICE_MAX_COMPUTE_UNITS, ctypes.c_uint32
                        ),
                        "global_mem_gb": round(mem / 1024**3, 2),
                    })
            platforms.append({
                "name": _cl_string(lib.clGetPlatformInfo, platform, _CL_PLATFORM_NAME),
                "version": _cl_string(lib.clGetPlatformInfo, platform, _CL_PLATFORM_VERSION),
                "devices": devices,
            })
        return {"present": True, "platforms": platforms}
    except Exception as exc:  # noqa: BLE001 - probe must never raise
        return {"present": True, "reason": f"probe error: {exc}"}


# ---------------------------------------------------------------------------
# OpenGL / OpenGL ES via EGL
# ---------------------------------------------------------------------------

# EGL constants (egl.h)
_EGL_SURFACE_TYPE = 0x3033
_EGL_PBUFFER_BIT = 0x0001
_EGL_RENDERABLE_TYPE = 0x3040
_EGL_OPENGL_BIT = 0x0008
_EGL_NONE = 0x3038
_EGL_OPENGL_API = 0x30A2
_EGL_PLATFORM_DEVICE_EXT = 0x313F
_EGL_CONTEXT_MAJOR_VERSION = 0x3098
_EGL_CONTEXT_MINOR_VERSION = 0x30FB
_EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD
_EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x00000001

# Highest core context first — the engine requests 4.6 core, so that is the first
# try; walk down to what the driver actually grants (mirrors gl-device-enum.py).
_EGL_CORE_VERSIONS = ((4, 6), (4, 5), (4, 3), (3, 3))

# GL constants (gl.h)
_GL_VENDOR = 0x1F00
_GL_RENDERER = 0x1F01
_GL_VERSION = 0x1F02
_GL_EXTENSIONS = 0x1F03
_GL_MAX_TEXTURE_SIZE = 0x0D33
_GL_CONTEXT_PROFILE_MASK = 0x9126
_GL_CONTEXT_CORE_PROFILE_BIT = 0x00000001
_GL_CONTEXT_COMPATIBILITY_PROFILE_BIT = 0x00000002

_GL_SOFTWARE_RENDERERS = ("llvmpipe", "softpipe", "swiftshader", "lavapipe", "software")

_GL_RELEVANT_EXTENSIONS = (
    "GL_EXT_texture_integer",
    "GL_ARB_shader_bit_encoding",
    "GL_NV_gpu_shader5",
    "GL_ARB_gpu_shader_fp64",
    "GL_EXT_color_buffer_half_float",
    "GL_ARB_color_buffer_float",
    "GL_EXT_color_buffer_float",
    "GL_ARB_ES3_compatibility",
    "GL_ARB_compute_shader",
    "GL_ARB_shader_storage_buffer_object",
    "GL_ARB_shader_image_load_store",
)


def _load_egl() -> Any | None:
    for name in ("libEGL.so.1", "libEGL.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _load_gl() -> Any | None:
    for name in ("libGL.so.1", "libGL.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _gl_version_tuple(text: str) -> tuple[int, int, int]:
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    if not match:
        return (0, 0, 0)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


def _query_current_gl(gl: Any, egl_version: str) -> dict[str, Any]:
    """Read GL identity + capabilities from the CURRENT context. Never raises."""
    gl.glGetString.restype = ctypes.c_char_p
    gl.glGetString.argtypes = [ctypes.c_uint32]
    gl.glGetIntegerv.argtypes = [ctypes.c_uint32, ctypes.c_void_p]

    def _str(constant: int) -> str:
        raw = gl.glGetString(constant)
        return raw.decode("utf-8", "replace") if raw else ""

    version_string = _str(_GL_VERSION)
    renderer = _str(_GL_RENDERER)
    vendor = _str(_GL_VENDOR)
    extensions = set(_str(_GL_EXTENSIONS).split())

    profile_mask = ctypes.c_int32(0)
    gl.glGetIntegerv(_GL_CONTEXT_PROFILE_MASK, ctypes.byref(profile_mask))
    if profile_mask.value & _GL_CONTEXT_CORE_PROFILE_BIT:
        profile = "core"
    elif profile_mask.value & _GL_CONTEXT_COMPATIBILITY_PROFILE_BIT:
        profile = "compatibility"
    else:
        profile = "unknown"

    max_texture_size = ctypes.c_int32(0)
    gl.glGetIntegerv(_GL_MAX_TEXTURE_SIZE, ctypes.byref(max_texture_size))

    is_es = version_string.upper().startswith("OPENGL ES")
    major, minor, patch = _gl_version_tuple(version_string)

    def version_at_least(a: int, b: int) -> bool:
        return (major, minor) >= (a, b)

    capabilities = {
        # Integer textures: core since GL 3.0 / GLSL 1.30, otherwise the
        # GL_EXT_texture_integer extension. Packed Q4 weights need this.
        "integer_textures": version_at_least(3, 0) or "GL_EXT_texture_integer" in extensions,
        # Bit-wise ops on integers: core since GL 3.3 / GLSL 3.30.
        "shader_bit_ops": version_at_least(3, 3) or "GL_ARB_shader_bit_encoding" in extensions,
        # 64-bit integers / extended bit ops.
        "gpu_shader5": "GL_NV_gpu_shader5" in extensions or version_at_least(4, 0),
        # fp64 arithmetic: core since GL 4.0.
        "fp64_shaders": version_at_least(4, 0) or "GL_ARB_gpu_shader_fp64" in extensions,
        # Rendering into a half-float image.
        "half_float_render": (
            "GL_EXT_color_buffer_half_float" in extensions
            or "GL_ARB_color_buffer_float" in extensions
            or "GL_EXT_color_buffer_float" in extensions
            or version_at_least(3, 0)
        ),
        "compute_shader": (
            "GL_ARB_compute_shader" in extensions or version_at_least(4, 3)
            or ((major, minor) >= (3, 1) and is_es)
        ),
    }

    lower_renderer = renderer.lower()
    software = any(tag in lower_renderer for tag in _GL_SOFTWARE_RENDERERS)

    return {
        "present": True,
        "usable": not software,
        "version": version_string,
        "version_tuple": [major, minor, patch],
        "es": is_es,
        "profile": profile,
        "renderer": renderer,
        "vendor": vendor,
        "egl_version": egl_version,
        "max_texture_size": max_texture_size.value,
        "extensions_count": len(extensions),
        "extensions": sorted(e for e in extensions if e in _GL_RELEVANT_EXTENSIONS),
        "capabilities": capabilities,
        "software_renderer": software,
        "reason": "software rasteriser - not an accelerator" if software else None,
    }


def _try_display(egl: Any, gl: Any, display: Any) -> dict[str, Any] | None:
    """Bring up a core context on one EGL display, query it, tear it down.

    Returns the GL info dict, or None if the display grants no OpenGL context.
    Tries the highest core version first (the engine asks for 4.6 core), then a
    default context for compatibility-only drivers, so a weak card is still named.
    """
    if not display:
        return None
    emaj, emin = ctypes.c_int32(0), ctypes.c_int32(0)
    if not egl.eglInitialize(display, ctypes.byref(emaj), ctypes.byref(emin)):
        return None
    egl_version = f"{emaj.value}.{emin.value}"
    info: dict[str, Any] | None = None
    try:
        if not egl.eglBindAPI(_EGL_OPENGL_API):
            return None
        attribs = (ctypes.c_int32 * 5)(
            _EGL_SURFACE_TYPE, _EGL_PBUFFER_BIT,
            _EGL_RENDERABLE_TYPE, _EGL_OPENGL_BIT,
            _EGL_NONE,
        )
        config = ctypes.c_void_p()
        n_configs = ctypes.c_int32(0)
        if not egl.eglChooseConfig(display, attribs, ctypes.byref(config), 1,
                                   ctypes.byref(n_configs)) or not n_configs.value:
            return None
        for mv, mn in _EGL_CORE_VERSIONS:
            ctx_attribs = (ctypes.c_int32 * 7)(
                _EGL_CONTEXT_MAJOR_VERSION, mv,
                _EGL_CONTEXT_MINOR_VERSION, mn,
                _EGL_CONTEXT_OPENGL_PROFILE_MASK, _EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                _EGL_NONE,
            )
            ctx = egl.eglCreateContext(display, config, None, ctx_attribs)
            if not ctx:
                continue
            if not egl.eglMakeCurrent(display, None, None, ctx):
                egl.eglDestroyContext(display, ctx)
                continue
            info = _query_current_gl(gl, egl_version)
            info["gl_core_requested"] = f"{mv}.{mn}"
            egl.eglMakeCurrent(display, None, None, None)
            egl.eglDestroyContext(display, ctx)
            break
        if info is None:
            ctx = egl.eglCreateContext(display, config, None, None)
            if ctx and egl.eglMakeCurrent(display, None, None, ctx):
                info = _query_current_gl(gl, egl_version)
                info["gl_core_requested"] = None
                egl.eglMakeCurrent(display, None, None, None)
                egl.eglDestroyContext(display, ctx)
        return info
    finally:
        egl.eglTerminate(display)


def opengl_info_linux() -> dict[str, Any]:
    """Desktop GL capability probe via EGL, device-aware. Stdlib + ctypes only.

    Enumerates EGL devices (EGL_EXT_device_enumeration + EGL_EXT_platform_device)
    and prefers a hardware renderer over the X default, which on a BMC/iGPU-X host
    is llvmpipe. Mirrors core/engine.cpp's hardware-pass device selection so the
    planning layer reports the same device the engine actually drives. Falls back
    to the default display when the device-enumeration extensions are absent.
    Anything that fails degrades to a reason rather than raising.
    """
    egl = _load_egl()
    if egl is None:
        return {"present": False, "reason": "libEGL.so not found"}
    gl = _load_gl()
    if gl is None:
        return {"present": False, "reason": "libGL.so not found"}

    try:
        egl.eglGetDisplay.restype = ctypes.c_void_p
        egl.eglGetDisplay.argtypes = [ctypes.c_void_p]
        egl.eglInitialize.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        egl.eglInitialize.restype = ctypes.c_int
        egl.eglBindAPI.argtypes = [ctypes.c_uint32]
        egl.eglBindAPI.restype = ctypes.c_int
        egl.eglChooseConfig.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ]
        egl.eglChooseConfig.restype = ctypes.c_int
        egl.eglCreateContext.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        egl.eglCreateContext.restype = ctypes.c_void_p
        egl.eglMakeCurrent.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        egl.eglMakeCurrent.restype = ctypes.c_int
        egl.eglDestroyContext.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        egl.eglDestroyContext.restype = ctypes.c_int
        egl.eglTerminate.argtypes = [ctypes.c_void_p]
        egl.eglTerminate.restype = ctypes.c_int
        egl.eglGetProcAddress.restype = ctypes.c_void_p
        egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]

        # Candidate displays: the X default first, then every EGL device. The
        # default is kept so a normal desktop host still works, but it no longer
        # wins by default — a hardware device outranks a software rasteriser.
        candidates: list[tuple[str, Any]] = []
        default = egl.eglGetDisplay(None)
        if default:
            candidates.append(("default-display", default))

        get_proc = egl.eglGetProcAddress
        qd_ptr = get_proc(b"eglQueryDevicesEXT")
        pd_ptr = get_proc(b"eglGetPlatformDisplayEXT")
        if qd_ptr and pd_ptr:
            query_devices = ctypes.CFUNCTYPE(
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
            )(qd_ptr)
            get_platform_display = ctypes.CFUNCTYPE(
                ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p
            )(pd_ptr)
            n = ctypes.c_int(0)
            query_devices(0, None, ctypes.byref(n))
            if n.value > 0:
                devs = (ctypes.c_void_p * n.value)()
                query_devices(n.value, devs, ctypes.byref(n))
                for i in range(n.value):
                    dd = get_platform_display(_EGL_PLATFORM_DEVICE_EXT, devs[i], None)
                    if dd:
                        candidates.append((f"egl-device-{i}", dd))

        results: list[dict[str, Any]] = []
        for label, dpy in candidates:
            info = _try_display(egl, gl, dpy)
            if info is not None:
                info["device"] = label
                results.append(info)

        if not results:
            return {"present": True, "usable": False,
                    "reason": "no EGL device granted an OpenGL context"}

        # Prefer hardware; among those, the highest GL version. Software is the
        # fallback only when no hardware device granted a context.
        hardware = [r for r in results if not r["software_renderer"]]
        pool = hardware or results
        best = max(pool, key=lambda r: tuple(r["version_tuple"]))
        best["devices"] = [
            {"device": r["device"], "renderer": r["renderer"], "version": r["version"],
             "profile": r["profile"], "software_renderer": r["software_renderer"]}
            for r in results
        ]
        best["device_selection"] = (
            "hardware-preferred EGL device enumeration" if hardware
            else "software fallback (no hardware EGL device granted a context)"
        )
        return best
    except Exception as exc:  # noqa: BLE001 - probe must never raise
        return {"present": True, "usable": False, "reason": f"probe error: {exc}"}


# ---------------------------------------------------------------------------
# aggregation into the profile's gpu / backends shape
# ---------------------------------------------------------------------------


def gpu_info_linux() -> dict[str, Any]:
    """NVIDIA GPU summary shaped like probe.gpu_info()'s result."""
    gpus = nvidia_gpus()
    vulkan = vulkan_info_linux()
    result: dict[str, Any] = {
        "present": bool(gpus),
        "gpus": gpus,
        "vulkan": vulkan,
        "primary": None,
        "cuda_usable": False,
        "vulkan_usable": bool(vulkan.get("usable")),
        "backends": ["cpu"],
        "blockers": [],
    }
    if not gpus:
        result["blockers"].append("no NVIDIA GPU detected")
        return result

    primary = gpus[0]
    cc = primary.get("compute_capability")
    major = minor = None
    if cc:
        match = re.match(r"(\d+)\.(\d+)", str(cc))
        if match:
            major, minor = int(match.group(1)), int(match.group(2))
    vram_mb = primary.get("vram_mb") or 0

    primary["compute_capability_source"] = "nvidia-smi" if cc else "unknown"
    primary["vram_gb"] = round(vram_mb / 1024, 2) if vram_mb else 0.0
    free_mb = primary.get("vram_free_mb") or 0
    primary["vram_free_gb"] = round(free_mb / 1024, 2) if free_mb else None
    primary["adapter_ram"] = vram_mb * 1024 * 1024 if vram_mb else 0

    if major is None:
        result["blockers"].append("compute capability unknown")
    elif (major, minor) < (7, 5):
        # Stock llama.cpp CUDA builds target sm_75+, but a locally built one may
        # not. Record the fact rather than pretending the card is unusable.
        result["blockers"].append(
            f"compute capability {cc} below llama.cpp stock CUDA floor (sm_75)"
        )
    else:
        result["cuda_usable"] = True
        result["backends"].insert(0, "cuda")

    if vulkan.get("present") and not vulkan.get("usable"):
        result["blockers"].append(f"Vulkan {vulkan.get('version')}: {vulkan.get('reason')}")
    if vulkan.get("usable"):
        result["backends"].insert(0, "vulkan")

    result["primary"] = primary
    return result


if __name__ == "__main__":  # pragma: no cover
    import json

    print(json.dumps({
        "cpu": cpu_info_linux(),
        "gpu": gpu_info_linux(),
        "opencl": opencl_info_linux(),
    }, indent=2))
