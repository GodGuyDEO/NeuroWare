"""NeuroWare compute-function enumeration (``neuroware.functions/1``).

``probe`` answers *what hardware is present*. This module answers the question an
adaptive engine actually needs: **which compute functions can this machine drive?**

The distinction is the whole point. A card can be present and still serve no path
(Vulkan 1.0 only, no fp16 in OpenCL), and a card can sit "below the spec floor" and
still run a locally built runtime. So every entry is read from the driver's own
reported surface; nothing is inferred from a model-name table.

Rules encoded here:

  * probe the runtime, not the spec sheet - ``llama-cli --list-devices`` decides
    CUDA usability, because ``sm_75`` is a build default, not a property;
  * when the Vulkan feature chain and the extension string disagree, the
    extension string wins (validated against ``vulkaninfo`` on this host);
  * OpenGL is the floor: integer textures + bit ops are enough for a packed-Q4
    path, and they exist far back in the GL timeline;
  * everything degrades to a reason rather than raising.

Output schema: ``neuroware.functions/1``.
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
from typing import Any

SCHEMA = "neuroware.functions/1"

# Where a CUDA runtime might live when it is not on the default loader path.
# A tree that ships a CUDA build does not ship its runtime; Ollama does, and a
# distro package usually does not.
_CUDA_RUNTIME_PATTERNS = (
    "/usr/local/cuda/lib64",
    "/usr/local/cuda-*/lib64",
    "/usr/local/lib/ollama/cuda_v*",
)

# Set by _llama_list_devices when the binary could not be run at all.
_last_llama_error: str | None = None

# Order the engine prefers, fastest-first where measurable. CPU is always last
# and always present.
PATH_ORDER = ("cuda", "vulkan", "opencl", "opengl", "cpu")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _parse_cc(cc: Any) -> tuple[int, int] | None:
    match = re.match(r"(\d+)\.(\d+)", str(cc or ""))
    return (int(match.group(1)), int(match.group(2))) if match else None


def _find_llama_binary() -> str | None:
    try:
        from .backends import runtime_info

        return runtime_info().get("llama-cli")
    except Exception:  # noqa: BLE001 - probing must never raise
        return None


def _loader_paths(binary: str) -> list[str]:
    """Directories to put on ``LD_LIBRARY_PATH`` for a carried llama.cpp binary.

    The binary's own directory first: a tree that ships a build puts
    ``libllama.so``/``libggml-cuda.so`` next to the executable. The CUDA runtime
    is frequently elsewhere — a distro package omits it, and Ollama ships its
    own — so those locations are searched too.
    """
    dirs = [os.path.dirname(os.path.abspath(binary))]
    for pattern in _CUDA_RUNTIME_PATTERNS:
        dirs.extend(sorted(glob.glob(pattern)))
    seen: set[str] = set()
    out: list[str] = []
    for d in dirs:
        real = os.path.realpath(d)
        if real not in seen and os.path.isdir(d):
            seen.add(real)
            out.append(d)
    return out


def _parse_device_list(stdout: str) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    pattern = re.compile(
        r"^\s*(CUDA|VULKAN|OPENCL|METAL|SYCL|BLAS|CPU)(\d*)\s*:\s*(.+?)\s+"
        r"\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)",
        re.IGNORECASE,
    )
    for line in stdout.splitlines():
        match = pattern.match(line)
        if match:
            devices.append({
                "backend": match.group(1).lower(),
                "index": int(match.group(2) or 0),
                "name": match.group(3),
                "vram_mb": int(match.group(4)),
                "free_mb": int(match.group(5)),
            })
    return devices


def llama_runtime_error() -> str | None:
    """Why the last ``llama-cli --list-devices`` attempt could not run, if it could not."""
    return _last_llama_error


def _llama_list_devices(binary: str) -> list[dict[str, Any]]:
    """Ask a real llama.cpp binary which accelerator devices it can see.

    This is the ground truth for "is CUDA usable here": a stock build refuses
    sm_60, a locally built one does not, and only the binary knows which it is.

    The binary is run with its own directory on ``LD_LIBRARY_PATH`` first, then
    again with the CUDA runtime locations added. Both matter: without the
    binary's directory the loader dies on ``libllama.so``, and without the
    runtime it dies on ``libcudart.so`` — and both failures look exactly like
    "no CUDA device", which is what used to be reported. If neither attempt
    runs, the loader's own message is recorded (see ``llama_runtime_error``)
    rather than guessed at.
    """
    global _last_llama_error
    base = os.path.dirname(os.path.abspath(binary))
    attempts = ([base], _loader_paths(binary))
    for dirs in attempts:
        env = None
        if sys.platform != "win32":
            env = dict(os.environ)
            prev = env.get("LD_LIBRARY_PATH")
            parts = list(dirs) + ([prev] if prev else [])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(parts)
        try:
            proc = subprocess.run(
                [binary, "--list-devices"],
                capture_output=True, text=True, timeout=60, errors="replace",
                shell=False, env=env,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            _last_llama_error = f"{type(exc).__name__}: {exc}"
            return []
        if proc.returncode == 0:
            _last_llama_error = None
            return _parse_device_list(proc.stdout or "")
        lines = (proc.stderr or proc.stdout or "").strip().splitlines()
        _last_llama_error = lines[-1].strip() if lines else f"exit status {proc.returncode}"
    return []


# ---------------------------------------------------------------------------
# per-path function detection
# ---------------------------------------------------------------------------


def cpu_functions(cpu: dict[str, Any] | None) -> dict[str, Any]:
    cpu = cpu or {}
    return {
        "present": True,
        "usable": True,
        "avx": bool(cpu.get("avx")),
        "avx2": bool(cpu.get("avx2")),
        "avx512": bool(cpu.get("avx512")),
        "fma": bool(cpu.get("fma")),
        "cores": cpu.get("cores"),
        "threads": cpu.get("threads"),
        "source": cpu.get("source") or "unknown",
    }


def cuda_functions(gpu: dict[str, Any] | None) -> dict[str, Any]:
    gpu = gpu or {}
    gpus = gpu.get("gpus") or []
    devices = []
    for gpu_entry in gpus:
        cc = _parse_cc(gpu_entry.get("compute_capability"))
        entry = {
            "name": gpu_entry.get("name"),
            "compute_capability": gpu_entry.get("compute_capability"),
            "vram_gb": gpu_entry.get("vram_gb")
            or (round(gpu_entry["vram_mb"] / 1024, 2) if gpu_entry.get("vram_mb") else None),
            "driver_version": gpu_entry.get("driver_version"),
            # Inferred from compute capability, not read from the driver. Only
            # used to pick a kernel precision; usability comes from the runtime.
            "precision": {
                "fp16": bool(cc and cc >= (5, 3)),
                "int8": bool(cc and cc >= (6, 1)),
                "bf16": bool(cc and cc >= (8, 0)),
                "fp8": bool(cc and cc >= (8, 9)),
            },
            "precision_source": "inferred-compute-capability",
        }
        devices.append(entry)

    runtime_devices = (
        _llama_list_devices(llama_binary) if (llama_binary := _find_llama_binary()) else []
    )
    runtime_cuda = [d for d in runtime_devices if d["backend"] == "cuda"]

    usable = bool(runtime_cuda)
    source = "llama-cli --list-devices"
    reason = None
    if not devices:
        reason = "no NVIDIA GPU reported by nvidia-smi"
        source = "nvidia-smi"
    elif not runtime_cuda:
        # No runtime device. Fall back to the compute-capability rule, but say
        # so — and if the binary was found but could not run, say why instead of
        # letting the fallback look like a measurement.
        cc = _parse_cc(devices[0].get("compute_capability"))
        usable = bool(cc and cc >= (7, 5))
        if llama_binary and llama_runtime_error():
            source = "llama-cli --list-devices (binary found, could not run)"
            reason = (
                f"the llama.cpp binary at {llama_binary} could not run: "
                f"{llama_runtime_error()}. CUDA usability is unconfirmed, not disproved"
            )
        else:
            source = "compute-capability heuristic (no llama-cli --list-devices result)"
            reason = None if usable else (
                "no CUDA device visible to a llama.cpp binary, and compute capability "
                f"{devices[0].get('compute_capability')} is below the stock sm_75 floor"
            )

    return {
        "present": bool(devices),
        "usable": usable,
        "devices": devices,
        "runtime_devices": runtime_cuda,
        "source": source,
        "reason": reason,
        "note": (
            "the sm_75 floor is a build default, not a hardware property; a llama.cpp "
            "built for this arch reports the device even below it"
        ),
    }


def _vulkan_feature(
    key: str,
    extensions: set[str],
    extension_name: str,
    features: dict[str, Any],
    filled: bool,
) -> tuple[bool, str, bool]:
    """Resolve one Vulkan feature from extensions and the features2 chain.

    Returns ``(value, source, disagreed)``. The extension string is authoritative
    when the two disagree - validated against ``vulkaninfo`` on this host, where
    the loader fills Vulkan11Features but leaves Vulkan12Features zeroed.
    """
    from_ext = extension_name in extensions
    from_feat = bool(features.get(key)) if key else False
    if not filled:
        return from_ext, "extension", False
    if from_feat == from_ext:
        return from_ext, "features2+extension", False
    return from_ext, "extension", True


def vulkan_functions(vulkan: dict[str, Any] | None) -> dict[str, Any]:
    vulkan = vulkan or {}
    instance_version = vulkan.get("instance_version")
    devices_out: list[dict[str, Any]] = []
    notes: list[str] = []

    for device in vulkan.get("devices") or []:
        if device.get("device_type") not in (1, 2):
            continue  # llvmpipe / swiftshader / a virtual device is not an accelerator
        extensions = set(device.get("extensions") or [])
        features = device.get("features") or {}
        filled = bool(device.get("features_filled"))

        functions = {}
        sources = {}
        disagreed = []
        for key, ext_name, feat_key in (
            ("shader_float16", "VK_KHR_shader_float16_int8", "shaderFloat16"),
            ("shader_int8", "VK_KHR_shader_float16_int8", "shaderInt8"),
            ("storage_16bit", "VK_KHR_16bit_storage", "storageBuffer16BitAccess"),
            ("storage_8bit", "VK_KHR_8bit_storage", "storageBuffer8BitAccess"),
            ("shader_float64", "VK_KHR_shader_float64", None),
            ("shader_int64", "VK_KHR_shader_int64", None),
        ):
            value, source, mismatch = _vulkan_feature(
                feat_key, extensions, ext_name, features, filled
            )
            functions[key] = value
            sources[key] = source
            if mismatch:
                disagreed.append(key)

        entry = {
            "index": device.get("index"),
            "name": device.get("name"),
            "api_version": device.get("api_version"),
            "device_type_name": device.get("device_type_name"),
            "extension_count": device.get("extension_count"),
            "extensions": sorted(extensions),
            "functions": functions,
            "feature_source": sources,
        }
        if not filled:
            entry["features2_filled"] = False
            notes.append(
                f"{device.get('name')}: VkPhysicalDeviceFeatures2 chain was not filled by "
                "the loader; capabilities inferred from device extensions"
            )
        if disagreed:
            entry["disagreements"] = disagreed
            notes.append(
                f"{device.get('name')}: features2 and the extension string disagree on "
                f"{', '.join(disagreed)}; the extension string wins"
            )
        devices_out.append(entry)

    api = None
    if instance_version:
        match = re.match(r"(\d+)\.(\d+)", str(instance_version))
        if match:
            api = (int(match.group(1)), int(match.group(2)))
    usable = bool(devices_out) and (api is None or api >= (1, 2))
    reason = None
    if not devices_out:
        reason = "no Vulkan GPU device (software rasterisers excluded)"
    elif api is not None and api < (1, 2):
        reason = f"Vulkan {instance_version} is below the 1.2 the backend requires"

    return {
        "present": bool(vulkan.get("present")),
        "usable": usable,
        "instance_version": instance_version,
        "devices": devices_out,
        "reason": reason,
        "notes": notes,
    }


def opencl_functions(backends: dict[str, Any] | None) -> dict[str, Any]:
    backends = backends or {}
    opencl = backends.get("opencl") or {}
    devices_out: list[dict[str, Any]] = []
    for platform in opencl.get("platforms") or []:
        for device in platform.get("devices") or []:
            if device.get("type") not in ("GPU", "ACCELERATOR"):
                continue
            extensions = set((device.get("extensions") or "").split())
            functions = {
                "fp16": "cl_khr_fp16" in extensions,
                "fp64": "cl_khr_fp64" in extensions,
                "int64_atomics": "cl_khr_int64_base_atomics" in extensions,
                "image_writes": "cl_khr_3d_image_writes" in extensions,
                "image2d_from_buffer": "cl_khr_image2d_from_buffer" in extensions,
            }
            devices_out.append({
                "platform": platform.get("name"),
                "name": device.get("name"),
                "type": device.get("type"),
                "opencl_c_version": device.get("opencl_c_version"),
                "compute_units": device.get("compute_units"),
                "global_mem_gb": device.get("global_mem_gb"),
                "functions": functions,
            })
    return {
        "present": bool(opencl.get("present")),
        "usable": bool(devices_out),
        "devices": devices_out,
        "reason": None if devices_out else "no OpenCL GPU device",
    }


def opengl_functions() -> dict[str, Any]:
    if sys.platform == "win32":
        return {
            "present": False,
            "usable": False,
            "reason": "windows GL probing is not implemented; needs a windowed context",
        }
    if sys.platform != "linux":
        return {"present": False, "usable": False, "reason": f"unsupported platform {sys.platform}"}
    try:
        from .linux_probe import opengl_info_linux

        info = opengl_info_linux()
    except Exception as exc:  # noqa: BLE001 - probe must never raise
        return {"present": False, "usable": False, "reason": f"opengl probe error: {exc}"}

    capabilities = info.get("capabilities") or {}
    usable = bool(info.get("present")) and bool(info.get("usable")) and bool(
        capabilities.get("integer_textures")
    )
    return {
        "present": bool(info.get("present")),
        "usable": usable,
        "version": info.get("version"),
        "version_tuple": info.get("version_tuple"),
        "es": info.get("es"),
        "profile": info.get("profile"),
        "renderer": info.get("renderer"),
        "egl_version": info.get("egl_version"),
        "max_texture_size": info.get("max_texture_size"),
        "extensions": info.get("extensions"),
        "functions": capabilities,
        "software_renderer": info.get("software_renderer"),
        "devices": info.get("devices"),
        "device_selection": info.get("device_selection"),
        "reason": info.get("reason") or (
            None if usable else "no integer-texture support (GL < 3.0 and no GL_EXT_texture_integer)"
        ),
    }


# ---------------------------------------------------------------------------
# ranking
# ---------------------------------------------------------------------------


def recommend_paths(report: dict[str, Any]) -> dict[str, Any]:
    """Order the usable paths, best first, with a reason for the winner."""
    usable = [name for name in PATH_ORDER if (report.get(name) or {}).get("usable")]
    paths = []
    for name in PATH_ORDER:
        section = report.get(name) or {}
        paths.append({
            "path": name,
            "usable": bool(section.get("usable")),
            "reason": section.get("reason"),
        })
    recommended = usable[0] if usable else "cpu"
    winner = report.get(recommended) or {}
    return {
        "usable": usable,
        "paths": paths,
        "recommended": {
            "path": recommended,
            "reason": winner.get("reason") or f"{recommended} is the best available compute path",
        },
    }


def functions_info(profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """Enumerate the compute functions this machine can drive. Never raises."""
    if profile is None:
        from .probe import probe

        profile = probe()

    gpu = profile.get("gpu") or {}
    backends = profile.get("backends") or {}
    cpu = profile.get("cpu") or {}

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "cpu": cpu_functions(cpu),
        "cuda": cuda_functions(gpu),
        "vulkan": vulkan_functions(gpu.get("vulkan") or {}),
        "opencl": opencl_functions(backends),
        "opengl": opengl_functions(),
    }
    report.update(recommend_paths(report))

    notes = []
    for name in ("vulkan", "opengl", "cuda", "opencl"):
        for note in (report.get(name) or {}).get("notes") or []:
            notes.append(note)
    if report["cuda"].get("usable") and report["vulkan"].get("usable"):
        notes.append(
            "both CUDA and Vulkan are usable; CUDA is preferred only because the runtime "
            "reported devices - measure before committing"
        )
    report["notes"] = list(dict.fromkeys(notes))
    return report


# ---------------------------------------------------------------------------
# human-readable output
# ---------------------------------------------------------------------------


def format_functions(report: dict[str, Any]) -> str:
    lines = [f"NeuroWare functions {report.get('schema', '?')}"]
    recommended = (report.get("recommended") or {}).get("path")
    lines.append(f"  recommended: {recommended}")

    cpu = report.get("cpu") or {}
    lines.append(
        f"  cpu       : avx={cpu.get('avx')} avx2={cpu.get('avx2')} "
        f"avx512={cpu.get('avx512')} fma={cpu.get('fma')}  [{cpu.get('source')}]"
    )

    cuda = report.get("cuda") or {}
    state = "usable" if cuda.get("usable") else "unusable"
    lines.append(f"  cuda      : {state}  [{cuda.get('source')}]")
    for device in cuda.get("devices") or []:
        precision = device.get("precision") or {}
        prec = " ".join(k for k, v in precision.items() if v) or "none"
        lines.append(
            f"      {device.get('name')} cc={device.get('compute_capability')} "
            f"vram={device.get('vram_gb')} GB precision=[{prec}]"
        )
    for device in cuda.get("runtime_devices") or []:
        lines.append(
            f"      runtime: {device.get('backend')}{device.get('index')} "
            f"{device.get('name')} ({device.get('vram_mb')} MiB)"
        )
    if cuda.get("reason"):
        lines.append(f"      reason: {cuda['reason']}")

    vulkan = report.get("vulkan") or {}
    state = "usable" if vulkan.get("usable") else "unusable"
    lines.append(
        f"  vulkan    : {state}  instance {vulkan.get('instance_version')}  "
        f"{vulkan.get('reason') or ''}".rstrip()
    )
    for device in vulkan.get("devices") or []:
        functions = device.get("functions") or {}
        enabled = " ".join(k for k, v in functions.items() if v) or "none"
        lines.append(
            f"      {device.get('name')} api={device.get('api_version')} "
            f"ext={device.get('extension_count')} functions=[{enabled}]"
        )
        if device.get("features2_filled") is False:
            lines.append("      (features2 chain unfilled; functions inferred from extensions)")

    opencl = report.get("opencl") or {}
    state = "usable" if opencl.get("usable") else "unusable"
    lines.append(f"  opencl    : {state}  {opencl.get('reason') or ''}".rstrip())
    for device in opencl.get("devices") or []:
        functions = device.get("functions") or {}
        enabled = " ".join(k for k, v in functions.items() if v) or "none"
        lines.append(
            f"      {device.get('name')} {device.get('opencl_c_version')} "
            f"cu={device.get('compute_units')} functions=[{enabled}]"
        )

    opengl = report.get("opengl") or {}
    state = "usable" if opengl.get("usable") else "unusable"
    lines.append(
        f"  opengl    : {state}  {opengl.get('version') or opengl.get('reason') or ''}".rstrip()
    )
    if opengl.get("functions"):
        enabled = " ".join(k for k, v in opengl["functions"].items() if v) or "none"
        lines.append(
            f"      {opengl.get('renderer')} max_tex={opengl.get('max_texture_size')} "
            f"functions=[{enabled}]"
        )

    lines.append(f"  paths     : {', '.join(report.get('usable') or []) or 'cpu only'}")
    if report.get("notes"):
        lines.append("  notes     :")
        for note in report["notes"]:
            lines.append(f"    - {note}")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    import json

    print(json.dumps(functions_info(), indent=2))
