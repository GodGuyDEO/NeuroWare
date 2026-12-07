"""NeuroWare dispatcher: turn a capability profile plus a model into a plan.

The dispatcher is the actual product. Everything else in NeuroWare exists to
make this function's output correct on hardware that the mainstream runtimes
ignore.
"""

from __future__ import annotations

import os
import shlex
from typing import Any

from .tiers import (
    RAM_CAP_FRACTION,
    VRAM_OVERHEAD_GB,
    compute_placement,
    format_placement,
    kv_bytes_per_token,
)

GB = 1024**3

CUDA_MIN_CC = (7, 5)
VULKAN_MIN = (1, 2, 0)

# PER_LAYER_SAFETY lives in tiers.py, next to the placement maths that uses it.


def estimate_kv_gb(model: dict[str, Any], ctx: int, cache_type: str = "f16") -> float:
    """Bytes-of-KV helper for callers that do not need a full placement."""
    per_token = kv_bytes_per_token(model, cache_type)
    if not per_token or not ctx:
        return 0.0
    return (per_token * ctx) / GB


def _pick_backend(
    gpu: dict[str, Any],
    functions: dict[str, Any] | None = None,
) -> tuple[str, list[str]]:
    """Choose the backend, preferring a measured capability report.

    The legacy ordering (CUDA > Vulkan > CPU) is a fallback for callers that did
    not pass a ``neuroware.functions/1`` report; it is a guess, not a measurement.
    """
    if functions:
        recommended = (functions.get("recommended") or {}).get("path")
        if recommended:
            paths = [p["path"] for p in functions.get("paths") or [] if p.get("usable")]
            return recommended, paths or [recommended]
    backends = gpu.get("backends") or ["cpu"]
    if "cuda" in backends:
        return "cuda", backends
    if "vulkan" in backends:
        return "vulkan", backends
    return "cpu", backends


def plan(
    profile: dict[str, Any],
    model: dict[str, Any],
    *,
    ctx: int | None = None,
    threads: int | None = None,
    cache_type: str = "f16",
    kv_offload: bool = True,
    llama_bin: str | None = None,
    extra_args: list[str] | None = None,
    bandwidth: dict[str, Any] | None = None,
    functions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a launch plan. Pure function - no I/O, no subprocesses.

    Pass a ``neuroware.functions/1`` report to make the backend choice
    measurement-driven; without one the static CUDA > Vulkan > CPU order is used.
    """
    cpu = profile.get("cpu") or {}
    ram = profile.get("ram") or {}
    gpu = profile.get("gpu") or {}
    primary = gpu.get("primary") or {}

    rationale: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []
    options: list[dict[str, str]] = []

    backend, backends = _pick_backend(gpu, functions)
    if backend == "cpu":
        blockers = gpu.get("blockers") or ["none"]
        rationale.append("no usable accelerator (blockers: " + "; ".join(blockers) + ")")
    elif functions:
        rationale.append(
            f"selected {backend} from the measured capability report "
            f"(usable: {', '.join(functions.get('usable') or []) or 'cpu only'})"
        )
    else:
        rationale.append(f"selected {backend} backend (available: {', '.join(backends)})")

    size = model.get("file_size") or 0
    layers = model.get("layers") or 0
    vram = primary.get("vram_gb") or 0.0
    ram_total = ram.get("total_gb") or 0.0
    ram_avail = ram.get("avail_gb") or 0.0

    if ctx is None:
        ctx = 2048 if ram_total and ram_total < 16 else 4096
    ctx = int(ctx)

    placement = compute_placement(
        profile, model, ctx=ctx, cache_type=cache_type, kv_offload=kv_offload,
        bandwidth=bandwidth, functions=functions,
    )
    layers_gpu = placement["layers"]["gpu"]
    kv_gb = placement["kv"]["gb"]
    kv_on_gpu = placement["kv"]["on_gpu"]

    rationale.append(
        f"bottleneck tier: {placement['bottleneck']} - {placement['bottleneck_detail']}"
    )
    rationale.extend(placement["rationale"])
    warnings.extend(placement["warnings"])

    if placement["needs_paging"]:
        warnings.append(
            f"model + context will exceed the hard cap of "
            f"{placement['tiers']['ram']['cap_gb']:.2f} GB system RAM "
            f"({RAM_CAP_FRACTION:.0%}); expect paging unless the model is memory-mapped"
        )

    cores = cpu.get("cores") or 0
    threads = int(threads or cores or os.cpu_count() or 4)
    threads = max(1, min(threads, 64))
    rationale.append(f"threads={threads} (physical cores reported: {cores or 'unknown'})")

    experts = model.get("expert_count") or 0
    if experts:
        options.append(
            {
                "flag": "--cpu-moe",
                "why": f"MoE model with {experts} experts; keeps expert layers in host RAM",
            }
        )
        options.append(
            {
                "flag": f"-n-cpu-moe {max(1, layers // 2)}",
                "why": "keep the MoE weights of the first N layers in the CPU",
            }
        )
        rationale.append(f"MoE model detected ({experts} experts); see suggested options")

    if model.get("bits_per_weight") is None:
        suggestions.append("quantisation unknown for this file - verify it loads before trusting the size math")
    elif size > 0 and ram_avail and (size / GB) > ram_avail * 0.6 and model["bits_per_weight"] > 4.5:
        suggestions.append(
            f"consider a smaller quant (Q4_K_M / Q3_K_M) to fit {ram_avail:.0f} GB of RAM"
        )
    if backend == "cpu" and size > 8 * GB:
        suggestions.append("CPU-only inference at this size will be slow; a Q3/Q2 quant helps more than threads do")

    args: list[str] = ["-ngl", str(layers_gpu), "-c", str(ctx), "-t", str(threads)]
    if not kv_on_gpu and backend != "cpu":
        args += ["--no-kv-offload"]
    if extra_args:
        args += list(extra_args)

    model_path = model.get("path") or "<model.gguf>"
    command = [llama_bin or "llama-cli", "-m", model_path] + args

    ranking = None
    if functions:
        ranking = {
            "recommended": (functions.get("recommended") or {}).get("path"),
            "usable": functions.get("usable"),
            "notes": functions.get("notes"),
        }

    return {
        "schema": "neuroware.plan/2",
        "backend": backend,
        "placement": placement,
        "backends_available": backends,
        "path_ranking": ranking,
        "args": args,
        "command": command,
        "layers_on_gpu": layers_gpu,
        "layers_total": layers,
        "context": ctx,
        "threads": threads,
        "kv_cache_gb": round(kv_gb, 3),
        "kv_offload": kv_on_gpu,
        "model_gb": round(size / GB, 3),
        "ram_gb": ram_total,
        "ram_avail_gb": ram_avail,
        "vram_gb": vram,
        "rationale": rationale,
        "warnings": warnings,
        "suggestions": suggestions,
        "options": options,
    }


def format_plan(p: dict[str, Any]) -> str:
    lines = [
        "NeuroWare plan",
        f"  backend       : {p['backend']}  (available: {', '.join(p['backends_available'])})",
        f"  model         : {p['model_gb']} GB  ({p['layers_total']} layers)",
        f"  layers on GPU : {p['layers_on_gpu']} / {p['layers_total']}",
        f"  context       : {p['context']}   (KV {p['kv_cache_gb']} GB, "
        f"{'on device' if p['kv_offload'] else 'on host'})",
        f"  threads       : {p['threads']}",
        f"  host RAM      : {p['ram_gb']} GB total / {p['ram_avail_gb']} GB free",
        f"  VRAM          : {p['vram_gb']} GB",
        f"  command       : {shlex.join(p['command'])}",
    ]
    if p.get("path_ranking"):
        ranking = p["path_ranking"]
        lines.append(
            f"  paths       : {', '.join(ranking.get('usable') or []) or 'cpu only'}"
            f"  (recommended: {ranking.get('recommended')})"
        )
    if p.get("placement"):
        lines.append("")
        lines.append(format_placement(p["placement"]))
    if p["rationale"]:
        lines.append("")
        lines.append("  why:")
        for item in p["rationale"]:
            lines.append(f"    - {item}")
    if p["warnings"]:
        lines.append("")
        lines.append("  warnings:")
        for item in p["warnings"]:
            lines.append(f"    - {item}")
    if p["suggestions"]:
        lines.append("")
        lines.append("  suggestions:")
        for item in p["suggestions"]:
            lines.append(f"    - {item}")
    if p["options"]:
        lines.append("")
        lines.append("  optional flags:")
        for item in p["options"]:
            lines.append(f"    - {item['flag']}: {item['why']}")
    return "\n".join(lines)
