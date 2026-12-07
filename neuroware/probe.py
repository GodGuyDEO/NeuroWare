"""NeuroWare hardware capability profiler.

Stdlib only. Emits a JSON-serialisable profile (``neuroware.profile/2``)
that the dispatcher turns into a concrete inference configuration.

Design rules:
  * never raise on a missing sensor - degrade to "unknown" instead;
  * label anything that is inferred rather than measured;
  * keep the profile small enough to diff between machines.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from typing import Any

POWERSHELL = (
    shutil.which("powershell")
    or r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
)

# llama.cpp stock CUDA builds target sm_75 and newer.
CUDA_MIN_CC = (7, 5)
# llama.cpp's Vulkan backend hard-requires Vulkan 1.2.
VULKAN_MIN = (1, 2, 0)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _run(cmd: list[str] | str, timeout: float = 20.0) -> str | None:
    """Run a command and return stdout, or None on any failure."""
    try:
        if isinstance(cmd, str):
            cmd = ["cmd", "/c", cmd]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            errors="replace",
            shell=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _powershell(script: str, timeout: float = 25.0) -> str | None:
    if not os.path.exists(POWERSHELL):
        return None
    return _run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", script], timeout)


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


def _cpu_name_registry() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:
        return None
    try:
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        winreg.CloseKey(key)
        return str(name).strip()
    except OSError:
        return None


def _cpu_counts() -> tuple[int, int, int]:
    """Return (cores, threads, max_clock_mhz)."""
    cores = threads = clock = 0
    out = _powershell(
        "$p = Get-CimInstance Win32_Processor | Select-Object -First 1; "
        '"$($p.NumberOfCores) $($p.NumberOfLogicalProcessors) $($p.MaxClockSpeed)"'
    )
    if out:
        parts = out.strip().split()
        if len(parts) >= 2:
            try:
                cores = int(parts[0])
                threads = int(parts[1])
                clock = int(parts[2]) if len(parts) > 2 else 0
            except ValueError:
                pass
    if not threads:
        threads = os.cpu_count() or 0
    if not cores:
        cores = max(1, threads // 2)
    return cores, threads, clock


def _infer_cpu_features(name: str) -> dict[str, Any]:
    """Infer SIMD support from the model string.

    Windows exposes no CPUID to user mode without a helper, so this is a
    heuristic. It only drives *hints* (thread counts, backend notes), never
    correctness, and the profile says so via ``source``.
    """
    n = (name or "").upper()
    result = {"avx": False, "avx2": False, "avx512": False, "fma": False, "source": "unknown"}

    intel = re.search(r"\bI([3579])-(\d{4,5})", n)
    if intel:
        digits = intel.group(2)
        gen = int(digits[0]) if len(digits) == 4 else int(digits[:2])
        result["avx"] = gen >= 2  # Sandy Bridge
        result["avx2"] = gen >= 4  # Haswell
        result["fma"] = gen >= 4
        result["avx512"] = gen >= 6 and ("XEON" in n or "I9-" in n)
        result["source"] = "inferred-intel-model"
        return result

    if "RYZEN" in n or "ATHLON" in n or "EPYC" in n:
        result["avx"] = True
        result["avx2"] = True
        result["fma"] = True
        result["avx512"] = bool(
            re.search(r"RYZEN\s*(7|9)\d{3}", n) or "EPYC 9" in n or "EPYC 7004" in n
        )
        result["source"] = "inferred-amd-model"
        return result

    if "XEON" in n:
        result["avx"] = True
        result["avx2"] = bool(re.search(r"XEON.*V[234]", n) or "SCALABLE" in n)
        result["fma"] = result["avx2"]
        result["avx512"] = "V4" in n or "SCALABLE" in n
        result["source"] = "inferred-xeon-model"
        return result

    if "CORE" in n or "PENTIUM" in n or "CELERON" in n:
        result["avx"] = True
        result["source"] = "inferred-intel-family"
    return result


def cpu_info() -> dict[str, Any]:
    if sys.platform != "win32":
        try:
            from .linux_probe import cpu_info_linux

            return cpu_info_linux()
        except Exception as exc:  # noqa: BLE001 - probe must never raise
            return {"name": "unknown", "cores": os.cpu_count() or 0,
                    "threads": os.cpu_count() or 0, "max_clock_mhz": 0,
                    "avx": False, "avx2": False, "avx512": False, "fma": False,
                    "source": f"linux-probe-error: {exc}"}
    name = _cpu_name_registry() or platform.processor() or "unknown"
    cores, threads, clock = _cpu_counts()
    feats = _infer_cpu_features(name)
    return {
        "name": name,
        "cores": cores,
        "threads": threads,
        "max_clock_mhz": clock,
        **feats,
    }


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def memory_info() -> dict[str, Any]:
    if sys.platform == "win32":
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return {
            "total_gb": round(stat.ullTotalPhys / 1024**3, 2),
            "avail_gb": round(stat.ullAvailPhys / 1024**3, 2),
            "load_percent": stat.dwMemoryLoad,
        }
    total = avail = 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) / 1024**2
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) / 1024**2
    except OSError:
        pass
    return {"total_gb": round(total, 2), "avail_gb": round(avail, 2), "load_percent": None}


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


def _gpu_wmi() -> list[dict[str, Any]]:
    out = _powershell(
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,AdapterRAM,DriverVersion,Status | "
        "ConvertTo-Json -Compress"
    )
    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        data = [data]
    gpus = []
    for item in data:
        gpus.append(
            {
                "name": item.get("Name") or "unknown",
                "adapter_ram": item.get("AdapterRAM") or 0,
                "driver_version": item.get("DriverVersion"),
                "status": item.get("Status"),
            }
        )
    return gpus


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        r"C:\Windows\System32\nvidia-smi.exe",
    ):
        if os.path.exists(candidate):
            return candidate
    return None


def _nvidia_smi() -> dict[str, Any]:
    exe = _find_nvidia_smi()
    if not exe:
        return {}
    info: dict[str, Any] = {}
    out = _run([exe], timeout=15)
    if out:
        match = re.search(
            r"Driver Version:\s*([\d.]+)\s+CUDA Version:\s*([\d.]+)", out
        )
        if match:
            info["driver_version"] = match.group(1)
            info["cuda_version"] = match.group(2)
    query = _run(
        [
            exe,
            # memory.free is the budget that actually matters: memory.total alone
            # plans against a card that is already occupied.
            "--query-gpu=compute_cap,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        timeout=15,
    )
    if query:
        parts = [p.strip() for p in query.strip().splitlines()[0].split(",")]
        if len(parts) >= 4:
            if parts[0] and parts[0] != "[N/A]":
                info["compute_capability"] = parts[0]
            if parts[1]:
                info["name"] = parts[1]
            try:
                info["vram_mb"] = int(float(parts[2]))
            except ValueError:
                pass
            try:
                info["vram_free_mb"] = int(float(parts[3]))
            except ValueError:
                pass
    return info


def _cc_from_name(name: str) -> str | None:
    """Fallback compute-capability lookup when nvidia-smi cannot report it."""
    n = (name or "").upper()
    n = n.replace("NVIDIA ", "").replace("GEFORCE ", "")
    table = [
        (r"GTX\s*(670|675|680|770|780)M", "3.0"),
        (r"GTX\s*(650|660|745|750|755|760|765)M?", "3.0"),
        (r"GTX\s*8[678]0M", "5.0"),
        (r"GTX\s*9[5678]0M", "5.2"),
        (r"GTX\s*10[5678]0", "6.1"),
        (r"RTX\s*20[678]0", "7.5"),
        (r"RTX\s*30[56789]0", "8.6"),
        (r"RTX\s*40[6789]0", "8.9"),
        (r"RTX\s*50[6789]0", "12.0"),
        (r"TITAN\s*V", "7.0"),
        (r"TESLA\s*K\d0", "3.5"),
        (r"TESLA\s*M\d0", "5.2"),
        (r"TESLA\s*P\d0", "6.0"),
        (r"TESLA\s*T4", "7.5"),
        (r"QUADRO\s*K\d{4}", "3.0"),
    ]
    for pattern, cc in table:
        if re.search(pattern, n):
            return cc
    return None


def _parse_cc(cc: Any) -> tuple[int | None, int | None]:
    if not cc:
        return None, None
    match = re.match(r"(\d+)\.(\d+)", str(cc))
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


# ---------------------------------------------------------------------------
# Vulkan
# ---------------------------------------------------------------------------

_VK_STRUCTURE_TYPE_APPLICATION_INFO = 1
_VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 2


class _VkApplicationInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int),
        ("pNext", ctypes.c_void_p),
        ("pApplicationName", ctypes.c_char_p),
        ("applicationVersion", ctypes.c_uint32),
        ("pEngineName", ctypes.c_char_p),
        ("engineVersion", ctypes.c_uint32),
        ("apiVersion", ctypes.c_uint32),
    ]


class _VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("pApplicationInfo", ctypes.POINTER(_VkApplicationInfo)),
        ("enabledLayerCount", ctypes.c_uint32),
        ("ppEnabledLayerNames", ctypes.c_void_p),
        ("enabledExtensionCount", ctypes.c_uint32),
        ("ppEnabledExtensionNames", ctypes.c_void_p),
    ]


class _VkPhysicalDeviceProperties(ctypes.Structure):
    # Trailing pad keeps the struct larger than the real Vulkan struct so the
    # loader never writes past our buffer.
    _fields_ = [
        ("apiVersion", ctypes.c_uint32),
        ("driverVersion", ctypes.c_uint32),
        ("vendorID", ctypes.c_uint32),
        ("deviceID", ctypes.c_uint32),
        ("deviceType", ctypes.c_int),
        ("deviceName", ctypes.c_char * 256),
        ("_pad", ctypes.c_byte * 1024),
    ]


def _vk_version_string(value: int) -> str:
    return f"{(value >> 22) & 0x7F}.{(value >> 12) & 0x3FF}.{value & 0xFFF}"


# Only a real GPU can serve as an accelerator. A CPU/virtual device (llvmpipe,
# swiftshader, lavapipe) reports the *loader's* version, which is newer than any
# hardware driver's, so a plain max() over api_version picks a software
# rasteriser.
_VK_DEVICE_TYPE_RANK = {2: 0, 1: 1, 3: 2, 4: 3}


def _best_vulkan_device(devices: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick a real GPU over a software rasteriser, then the newest API version."""
    if not devices:
        return None
    pool = [d for d in devices if d.get("device_type") in (1, 2)] or devices
    return min(
        pool,
        key=lambda d: (
            _VK_DEVICE_TYPE_RANK.get(d.get("device_type"), 9),
            tuple(-int(x) for x in str(d.get("api_version", "0.0")).split(".")),
        ),
    )


def vulkan_info() -> dict[str, Any]:
    if sys.platform != "win32":
        return {"present": False, "usable": False, "reason": "windows-only probe"}
    dll = None
    for candidate in (
        r"C:\Windows\System32\vulkan-1.dll",
        r"C:\Windows\SysWOW64\vulkan-1.dll",
    ):
        if os.path.exists(candidate):
            try:
                dll = ctypes.WinDLL(candidate)
                break
            except OSError:
                continue
    if dll is None:
        return {"present": False, "usable": False, "reason": "vulkan-1.dll not found"}

    try:
        app = _VkApplicationInfo()
        app.sType = _VK_STRUCTURE_TYPE_APPLICATION_INFO
        app.pApplicationName = b"NeuroWare"
        app.applicationVersion = 1
        app.pEngineName = b"NeuroWare"
        app.engineVersion = 1
        app.apiVersion = 1 << 22  # request 1.0; loader returns its real version

        create_info = _VkInstanceCreateInfo()
        create_info.sType = _VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
        create_info.pApplicationInfo = ctypes.pointer(app)

        dll.vkCreateInstance.argtypes = [
            ctypes.POINTER(_VkInstanceCreateInfo),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        dll.vkCreateInstance.restype = ctypes.c_int
        instance = ctypes.c_void_p()
        rc = dll.vkCreateInstance(ctypes.byref(create_info), None, ctypes.byref(instance))
        if rc != 0 or not instance.value:
            return {
                "present": True,
                "usable": False,
                "reason": f"vkCreateInstance failed (rc={rc})",
            }

        count = ctypes.c_uint32(0)
        dll.vkEnumeratePhysicalDevices.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        dll.vkEnumeratePhysicalDevices.restype = ctypes.c_int
        dll.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
        if count.value == 0:
            return {"present": True, "usable": False, "reason": "no physical devices"}

        devices_array = (ctypes.c_void_p * count.value)()
        dll.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), devices_array)

        dll.vkGetPhysicalDeviceProperties.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_VkPhysicalDeviceProperties),
        ]
        dll.vkGetPhysicalDeviceProperties.restype = None

        props = _VkPhysicalDeviceProperties()
        devices = []
        for i in range(count.value):
            dll.vkGetPhysicalDeviceProperties(devices_array[i], ctypes.byref(props))
            devices.append(
                {
                    "name": props.deviceName.decode("utf-8", "replace"),
                    "api_version": _vk_version_string(props.apiVersion),
                    "device_type": props.deviceType,
                }
            )

        # Prefer a real GPU over a software rasteriser, then the newest version.
        best = _best_vulkan_device(devices)
        if best is None:
            return {"present": True, "usable": False, "reason": "no physical devices"}
        api = tuple(int(x) for x in best["api_version"].split("."))
        usable = api >= VULKAN_MIN
        return {
            "present": True,
            "usable": usable,
            "version": best["api_version"],
            "devices": devices,
            "reason": None if usable else "llama.cpp Vulkan backend requires >= 1.2",
        }
    except Exception as exc:  # noqa: BLE001 - probe must never raise
        return {"present": True, "usable": False, "reason": f"probe error: {exc}"}


# ---------------------------------------------------------------------------
# GPU aggregation
# ---------------------------------------------------------------------------


def gpu_info() -> dict[str, Any]:
    if sys.platform != "win32":
        try:
            from .linux_probe import gpu_info_linux

            return gpu_info_linux()
        except Exception as exc:  # noqa: BLE001 - probe must never raise
            return {
                "present": False, "gpus": [],
                "vulkan": {"present": False, "usable": False,
                           "reason": f"linux-probe-error: {exc}"},
                "primary": None, "cuda_usable": False, "vulkan_usable": False,
                "backends": ["cpu"],
                "blockers": [f"linux gpu probe failed: {exc}"],
            }
    gpus = _gpu_wmi()
    vulkan = vulkan_info()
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

    primary = None
    for gpu in gpus:
        name = (gpu.get("name") or "").upper()
        if any(tag in name for tag in ("NVIDIA", "GEFORCE", "QUADRO", "TESLA")):
            primary = gpu
            break
    if primary is None and gpus:
        primary = gpus[0]

    if primary is None:
        result["blockers"].append("no GPU detected")
        return result

    name = primary.get("name") or ""
    is_nvidia = any(tag in name.upper() for tag in ("NVIDIA", "GEFORCE", "QUADRO", "TESLA"))
    smi = _nvidia_smi() if is_nvidia else {}

    cc = smi.get("compute_capability") or _cc_from_name(name)
    cc_source = "nvidia-smi" if smi.get("compute_capability") else ("name-table" if cc else "unknown")
    vram_mb = smi.get("vram_mb")
    if not vram_mb:
        raw = primary.get("adapter_ram") or 0
        # Win32_VideoController.AdapterRAM is a 32-bit field and can under-report.
        vram_mb = raw // (1024 * 1024) if raw else 0

    primary["compute_capability"] = cc
    primary["compute_capability_source"] = cc_source
    primary["vram_gb"] = round(vram_mb / 1024, 2) if vram_mb else 0.0
    free_mb = smi.get("vram_free_mb")
    primary["vram_free_gb"] = round(free_mb / 1024, 2) if free_mb else None
    primary["driver_version"] = smi.get("driver_version") or primary.get("driver_version")
    primary["cuda_version"] = smi.get("cuda_version")

    major, minor = _parse_cc(cc)
    if major is None:
        result["blockers"].append("compute capability unknown")
    elif (major, minor) < CUDA_MIN_CC:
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


# ---------------------------------------------------------------------------
# OS
# ---------------------------------------------------------------------------


def os_info() -> dict[str, Any]:
    if sys.platform == "win32":
        ver = sys.getwindowsversion()
        return {
            "system": "Windows",
            "release": f"{ver.major}.{ver.minor}",
            "build": ver.build,
            "machine": platform.machine(),
            "python": platform.python_version(),
        }
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def probe() -> dict[str, Any]:
    """Collect a full capability profile. Never raises."""
    profile: dict[str, Any] = {"schema": "neuroware.profile/2"}
    from .backends import backend_info

    for key, fn in (
        ("os", os_info),
        ("cpu", cpu_info),
        ("ram", memory_info),
        ("gpu", gpu_info),
        ("backends", backend_info),
    ):
        try:
            profile[key] = fn()
        except Exception as exc:  # noqa: BLE001
            profile[key] = {"error": str(exc)}
    return profile


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(probe(), indent=2))
