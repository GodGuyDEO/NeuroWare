"""Memory-tier placement: decide which part of a model lives in which tier.

Three tiers, fastest to slowest:

  vram   the accelerator's own memory
  ram    host memory - the weights llama.cpp did not offload, plus activations
  disk   the model file itself, reached through mmap

This is the answer to "pool the model in system RAM and use the GPU as an
accelerator": the GPU does not need to hold the model, it only needs to hold
enough of it to keep the host from being the bottleneck. The planner therefore
reports the split *and* which tier will actually limit throughput, instead of
implying the run will be fast.

Conservative by construction: the per-layer estimate is derived from
``file_size / layer_count``, which over-estimates a layer (embeddings and the
output head are counted too), so the planner under-offloads rather than OOMs.
"""

from __future__ import annotations

from typing import Any

GB = 1024**3

# VRAM reserved for context buffers, scratch and runtime overhead.
VRAM_OVERHEAD_GB = 0.35
# HARD CAP: a model plus its context is never planned to use more than this
# share of total system RAM. The remainder is left for the OS and everything
# else on the machine. The budget is additionally clamped to what is free.
RAM_CAP_FRACTION = 0.75
# file_size / layer_count over-estimates a layer - the safe direction.
PER_LAYER_SAFETY = 0.9
# Rough host-side activation + scratch budget per non-offloaded layer.
ACTIVATION_PER_LAYER_GB = 0.02

SCHEMA = "neuroware.placement/1"


def kv_bytes_per_token(model: dict[str, Any], cache_type: str = "f16") -> int | None:
    """Bytes of KV cache consumed per token.

    This is 2 (K and V) * total_kv_heads * head_dim elements, where
    ``total_kv_heads`` is the sum of ``attention.head_count_kv`` over layers.
    GGUF stores that field either as one scalar (the common case) or as a
    per-layer array: lfm3 alternates layers that carry no KV at all, so the sum
    is the only correct reading.
    ``head_dim`` is derived as embedding_length / head_count, which is exact
    for the vast majority of GGUF architectures.
    """
    layers = model.get("layers") or 0
    n_embd = model.get("embedding_length") or 0
    heads = model.get("head_count") or 0
    raw_kv = model.get("head_count_kv")
    if not (isinstance(n_embd, (int, float)) and isinstance(heads, (int, float)) and heads):
        return None
    head_dim = max(1, int(n_embd) // int(heads))
    elem = 2 if cache_type in ("f16", "bf16") else 1
    if isinstance(raw_kv, (list, tuple)):
        total_kv_heads = sum(int(v) for v in raw_kv if isinstance(v, (int, float)))
        if not total_kv_heads:
            return None
        return 2 * total_kv_heads * head_dim * elem
    if not isinstance(raw_kv, (int, float)):
        return None
    heads_kv = raw_kv or heads
    if not (layers and heads_kv):
        return None
    return 2 * layers * heads_kv * head_dim * elem


def kv_bytes(model: dict[str, Any], ctx: int, cache_type: str = "f16") -> int:
    per_token = kv_bytes_per_token(model, cache_type)
    if not per_token or not ctx:
        return 0
    return per_token * ctx


def per_layer_bytes(model: dict[str, Any]) -> float:
    """Estimated bytes of device memory per transformer block."""
    layers = model.get("layers") or 0
    size = model.get("file_size") or 0
    if not (layers and size):
        return 0.0
    return (size / layers) * PER_LAYER_SAFETY


def pick_backend(gpu: dict[str, Any], functions: dict[str, Any] | None = None) -> str:
    """Choose a backend, preferring a measured capability report.

    ``gpu["backends"]`` is what the hardware *reports*, not whether a runtime can
    drive it — a stock llama.cpp build refuses sm_60 while a locally built one
    does not. When a ``neuroware.functions/1`` report is supplied its
    recommendation wins; the static CUDA > Vulkan > CPU order is only a fallback
    for callers that did not measure.
    """
    if functions:
        recommended = (functions.get("recommended") or {}).get("path")
        if recommended:
            return str(recommended)
    backends = gpu.get("backends") or ["cpu"]
    if "cuda" in backends:
        return "cuda"
    if "vulkan" in backends:
        return "vulkan"
    return "cpu"


def compute_placement(
    profile: dict[str, Any],
    model: dict[str, Any],
    *,
    ctx: int = 4096,
    cache_type: str = "f16",
    kv_offload: bool = True,
    bandwidth: dict[str, Any] | None = None,
    functions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the tier placement for a model on a machine. Pure function."""
    gpu = profile.get("gpu") or {}
    ram = profile.get("ram") or {}
    primary = gpu.get("primary") or {}
    backend = pick_backend(gpu, functions)

    vram_total = float(primary.get("vram_gb") or 0.0)
    # Capacity is what is actually available, not what the card physically has.
    # A busy card can report 22 GB total and 4 GB free; planning against the
    # former over-commits by everything already resident. Fall back to total only
    # when free memory is unavailable (non-NVIDIA paths).
    free_raw = primary.get("vram_free_gb")
    vram = float(free_raw) if free_raw else vram_total
    ram_total = float(ram.get("total_gb") or 0.0)
    ram_avail = float(ram.get("avail_gb") or 0.0)

    size = float(model.get("file_size") or 0)
    model_gb = size / GB
    layers = int(model.get("layers") or 0)
    per_layer_gb = per_layer_bytes(model) / GB

    ctx = int(ctx or 0)
    kv_gb = kv_bytes(model, ctx, cache_type) / GB

    if bandwidth is None:
        bandwidth = profile.get("bandwidth")
    ram_bw = ((bandwidth or {}).get("ram") or {}).get("gb_s")
    vram_bw = ((bandwidth or {}).get("vram") or {}).get("gb_s")

    # Offloading pays only if the accelerator moves bytes faster than host
    # memory. A slower accelerator adds a host round-trip per layer and makes
    # decode worse, so the planner declines it rather than offloading because a
    # GPU happens to exist.
    offload_worthwhile = backend != "cpu"
    offload_note: str | None = None
    if offload_worthwhile and vram_bw is not None and ram_bw is not None:
        offload_worthwhile = vram_bw > ram_bw
        if not offload_worthwhile:
            offload_note = (
                f"accelerator bandwidth {vram_bw} GB/s <= host {ram_bw} GB/s: "
                "offloading would slow decode, so it is declined"
            )
    elif offload_worthwhile:
        offload_note = (
            "tier bandwidth not measured; the offload decision is capacity-only "
            "and unverified"
        )

    kv_on_gpu = bool(kv_offload and offload_worthwhile and vram > 0)

    rationale: list[str] = []
    warnings: list[str] = []

    if backend == "cpu" and vram_bw and ram_bw and vram_bw > ram_bw:
        warnings.append(
            f"a faster accelerator is present ({vram_bw} GB/s vs host {ram_bw} GB/s) "
            "but no supported backend can drive it"
        )

    # --- VRAM tier -------------------------------------------------------
    layers_gpu = 0
    vram_used_gb = 0.0
    if backend == "cpu":
        rationale.append("no usable accelerator: the whole model is planned for host memory")
    elif not offload_worthwhile:
        rationale.append(offload_note)
    elif vram <= 0:
        warnings.append("VRAM size unknown; cannot plan an offload")
    elif per_layer_gb <= 0:
        warnings.append("could not size the model (missing layer count); defaulting to no offload")
    else:
        if free_raw and vram_total - vram > 0.05:
            rationale.append(
                f"planning against {vram:.2f} GB free of {vram_total:.2f} GB total "
                f"({vram_total - vram:.2f} GB already resident on the card)"
            )
        budget = vram - VRAM_OVERHEAD_GB - (kv_gb if kv_on_gpu else 0.0)
        if budget <= 0:
            warnings.append(
                f"VRAM {vram:.2f} GB is exhausted by the KV cache ({kv_gb:.2f} GB) "
                f"plus overhead; offloading nothing"
            )
            rationale.append("VRAM budget exhausted before any layer could be placed")
        else:
            layers_gpu = max(0, min(layers, int(budget // per_layer_gb)))
            vram_used_gb = layers_gpu * per_layer_gb + (kv_gb if kv_on_gpu else 0.0)
            rationale.append(
                f"VRAM {vram:.2f} GB - overhead {VRAM_OVERHEAD_GB:.2f} GB"
                + (f" - KV {kv_gb:.2f} GB" if kv_on_gpu else "")
                + f" => {layers_gpu}/{layers} blocks fit"
                + f" (est. {per_layer_gb:.2f} GB/block)"
            )

    layers_cpu = layers - layers_gpu
    weights_gpu_gb = layers_gpu * per_layer_gb
    weights_cpu_gb = max(0.0, model_gb - weights_gpu_gb)

    # llama.cpp places the *last* N blocks on the device:
    #   i_gpu_start = n_layer_all + 1 - n_gpu_layers
    # Its layer indices run 0..n_layer_all, where index 0 is the input layer and
    # is always kept on the host. Measured on this box with a 24-block model:
    # -ngl 24 -> "offloaded 24/25", layer 0 on CPU, layers 1-24 on CUDA;
    # -ngl 5  -> "offloaded 5/25", layers 20-24 on CUDA.
    if layers_gpu > 0:
        gpu_range = f"{layers + 1 - layers_gpu}-{layers}"
        # index 0 (input layer) plus blocks 1..(layers - layers_gpu)
        cpu_range = f"0-{layers - layers_gpu}" if layers_cpu else None
    else:
        gpu_range = None
        cpu_range = f"0-{layers}" if layers else None

    # --- RAM tier --------------------------------------------------------
    activation_gb = layers_cpu * ACTIVATION_PER_LAYER_GB
    kv_host_gb = 0.0 if kv_on_gpu else kv_gb
    ram_used_gb = weights_cpu_gb + kv_host_gb + activation_gb
    if ram_total:
        ram_cap_gb = ram_total * RAM_CAP_FRACTION
        # The cap bounds the plan; it is not a promise about what is free.
        ram_budget_gb = min(ram_cap_gb, ram_avail) if ram_avail else ram_cap_gb
    else:
        ram_cap_gb = ram_avail
        ram_budget_gb = ram_avail
    resident = bool(ram_budget_gb) and ram_used_gb <= ram_budget_gb
    paged_gb = 0.0 if resident else max(0.0, ram_used_gb - ram_budget_gb)
    ram_headroom_gb = ram_budget_gb - ram_used_gb

    # --- predicted decode speed ------------------------------------------
    # Decode reads a model's weights roughly once per token, so a tier's
    # tokens-per-second is bandwidth / weight-bytes. This is an upper bound: it
    # ignores dequantisation and compute.
    total_weights_gb = weights_cpu_gb + weights_gpu_gb

    def _tps(weight_gb: float, bw: float | None) -> float | None:
        return round(bw / weight_gb, 2) if (weight_gb and bw) else None

    if offload_worthwhile and ram_bw and vram_bw:
        time_per_token = weights_cpu_gb / ram_bw + weights_gpu_gb / vram_bw
        planned_tps = round(1.0 / time_per_token, 2) if time_per_token > 0 else None
    else:
        planned_tps = _tps(total_weights_gb, ram_bw)
    predicted = {
        "planned": planned_tps,
        "all_host": _tps(total_weights_gb, ram_bw),
        "all_device": _tps(total_weights_gb, vram_bw),
        "note": "upper bound: assumes each weight byte is read once per token",
    }

    kv_location = "vram" if kv_on_gpu else "ram"
    rationale.append(
        f"KV cache {kv_gb:.2f} GB at ctx={ctx} ({cache_type}) -> {kv_location}"
    )
    rationale.append(
        f"host tier needs {ram_used_gb:.2f} GB "
        f"({weights_cpu_gb:.2f} weights + {kv_host_gb:.2f} KV + "
        f"{activation_gb:.2f} activations) against a {ram_budget_gb:.2f} GB budget "
        f"(hard cap {RAM_CAP_FRACTION:.0%} of {ram_total:.2f} GB system RAM)"
    )

    # --- disk tier -------------------------------------------------------
    # llama.cpp memory-maps the model by default, so the file is always the
    # backing store; ``resident`` says whether the working set actually stays
    # in RAM or has to page.
    mmap = True
    if paged_gb > 0:
        warnings.append(
            f"model + context needs {ram_used_gb:.2f} GB, over the hard cap of "
            f"{ram_budget_gb:.2f} GB ({RAM_CAP_FRACTION:.0%} of system RAM); "
            f"{paged_gb:.2f} GB will page from disk"
        )
    elif not resident and not ram_budget_gb:
        warnings.append("available RAM unknown; residency could not be determined")

    # --- bottleneck ------------------------------------------------------
    if paged_gb > 0:
        bottleneck = "disk"
        detail = (
            f"{paged_gb:.2f} GB must come from disk - expect paging, not inference"
        )
    elif backend == "cpu":
        bottleneck = "cpu"
        detail = (
            f"all {layers} blocks run on the host; throughput is set by CPU "
            f"memory bandwidth and cores, not by the GPU"
        )
    elif layers_cpu > 0:
        bottleneck = "cpu"
        detail = (
            f"{layers_cpu}/{layers} blocks stay on the host and dominate latency; "
            f"the {layers_gpu} offloaded blocks only accelerate the rest"
        )
    else:
        bottleneck = "vram"
        detail = "every block is offloaded; throughput is set by device bandwidth"

    tiers = {
        "vram": {
            "capacity_gb": round(vram, 2),
            "total_gb": round(vram_total, 2),
            "used_gb": round(vram_used_gb, 2),
            "headroom_gb": round(vram - vram_used_gb, 2),
            "holds": (
                ([f"{layers_gpu} transformer blocks"] if layers_gpu else [])
                + ([f"KV cache ({cache_type}, ctx={ctx})"] if kv_on_gpu else [])
            ) or ["nothing - no accelerator"],
        },
        "ram": {
            "capacity_gb": round(ram_total, 2),
            "cap_gb": round(ram_cap_gb, 2),
            "available_gb": round(ram_avail, 2),
            "budget_gb": round(ram_budget_gb, 2),
            "used_gb": round(ram_used_gb, 2),
            "headroom_gb": round(ram_headroom_gb, 2),
            "holds": [f"{layers_cpu} transformer blocks"]
            + ([f"KV cache ({cache_type})"] if not kv_on_gpu and kv_gb else [])
            + ["activations + scratch"],
        },
        "disk": {
            "file_gb": round(model_gb, 2),
            "paged_gb": round(paged_gb, 2),
            "holds": ["model file (mmap backing store)" if mmap else "model file"],
        },
    }

    return {
        "schema": SCHEMA,
        "backend": backend,
        "layers": {
            "total": layers,
            "gpu": layers_gpu,
            "cpu": layers_cpu,
            "gpu_range": gpu_range,
            "cpu_range": cpu_range,
        },
        "weights": {
            "total_gb": round(model_gb, 2),
            "per_layer_gb": round(per_layer_gb, 3),
            "gpu_gb": round(weights_gpu_gb, 2),
            "cpu_gb": round(weights_cpu_gb, 2),
        },
        "kv": {
            "gb": round(kv_gb, 3),
            "bytes_per_token": kv_bytes_per_token(model, cache_type),
            "cache_type": cache_type,
            "on_gpu": kv_on_gpu,
            "location": kv_location,
        },
        "tiers": tiers,
        "context": ctx,
        "resident": resident,
        "mmap": mmap,
        "needs_paging": paged_gb > 0,
        "paged_gb": round(paged_gb, 2),
        "bandwidth": {
            "measured": bandwidth is not None,
            "ram_gb_s": ram_bw,
            "vram_gb_s": vram_bw,
        },
        "offload_worthwhile": offload_worthwhile,
        "offload_note": offload_note,
        "predicted": predicted,
        "bottleneck": bottleneck,
        "bottleneck_detail": detail,
        "rationale": rationale,
        "warnings": warnings,
    }


def format_placement(p: dict[str, Any]) -> str:
    lines = ["Memory tiers"]
    for name in ("vram", "ram", "disk"):
        tier = p["tiers"][name]
        if name == "vram":
            total = tier.get("total_gb")
            if total is not None and abs(float(total) - float(tier["capacity_gb"])) > 0.05:
                lines.append(
                    f"  vram  : {tier['used_gb']} / {tier['capacity_gb']} GB free used "
                    f"(headroom {tier['headroom_gb']} GB, card total {total} GB)"
                )
            else:
                lines.append(
                    f"  vram  : {tier['used_gb']} / {tier['capacity_gb']} GB used "
                    f"(headroom {tier['headroom_gb']} GB)"
                )
        elif name == "ram":
            lines.append(
                f"  ram   : {tier['used_gb']} of {tier['budget_gb']} GB budget "
                f"(cap {tier['cap_gb']} GB = {RAM_CAP_FRACTION:.0%} of "
                f"{tier['capacity_gb']} GB, headroom {tier['headroom_gb']} GB)"
            )
        else:
            lines.append(
                f"  disk  : file {tier['file_gb']} GB, {tier['paged_gb']} GB paged in"
            )
        for hold in tier["holds"]:
            lines.append(f"           - {hold}")

    layers = p["layers"]
    # Range numbers are llama.cpp layer indices: 0 is the input layer, which
    # llama.cpp always keeps on the host, so "layers 20-24" is 5 device blocks.
    split = (
        f"last {layers['gpu']} blocks on device (llama.cpp layers {layers['gpu_range']}), "
        f"first {layers['cpu']} blocks on host"
        if layers["gpu"]
        else f"all {layers['total']} blocks on host"
    )
    lines.append(f"  split  : {split}")
    lines.append(
        f"  kv     : {p['kv']['gb']} GB ({p['kv']['cache_type']}) in {p['kv']['location']}"
    )
    lives = "resident in RAM" if p["resident"] else f"PAGED ({p['paged_gb']} GB from disk)"
    lines.append(f"  lives  : {lives}")
    if p["offload_worthwhile"]:
        decision = "offload"
        if p["bandwidth"]["measured"]:
            decision += (
                f" (device {p['bandwidth']['vram_gb_s']} GB/s vs host "
                f"{p['bandwidth']['ram_gb_s']} GB/s)"
            )
    elif p["backend"] == "cpu":
        decision = "no usable backend - everything stays on the host"
    else:
        decision = "do NOT offload"
    lines.append(f"  offload: {decision}")
    if p.get("offload_note"):
        lines.append(f"           - {p['offload_note']}")
    predicted = p.get("predicted") or {}
    if predicted.get("planned"):
        lines.append(
            f"  predict: {predicted['planned']} tok/s planned"
            + (f" | {predicted['all_host']} all-host"
               f" | {predicted['all_device']} all-device"
               if predicted.get("all_host") or predicted.get("all_device") else "")
        )
        lines.append(f"           - {predicted['note']}")
    lines.append(f"  limited by : {p['bottleneck']} - {p['bottleneck_detail']}")
    if p["warnings"]:
        lines.append("")
        lines.append("  tier warnings:")
        for item in p["warnings"]:
            lines.append(f"    - {item}")
    return "\n".join(lines)
