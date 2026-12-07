"""Does promoting frequently-used blocks into the fast tier pay off?

Input is a measured per-expert routing trace - ``llama-imatrix`` counts, for
every expert, how many token slots were routed to it - plus measured tier
bandwidth. Output is the predicted decode time per token under each placement
policy.

The point is to answer "how many percent does this buy on *this* hardware, with
*this* skew?" rather than "does the idea sound good in principle?".
"""

from __future__ import annotations

import os
import re
from typing import Any

from .gguf import read_data_base, read_tensor_f32, read_tensor_index

GB = 1024**3
SCHEMA = "neuroware.promotion/1"

_TRACE_TENSOR = re.compile(r"^blk\.(\d+)\.ffn_gate_exps\.weight\.counts$")


def load_trace(path: str) -> list[list[float]]:
    """Per-layer, per-expert routing counts from a llama-imatrix GGUF.

    ``llama-imatrix`` increments ``counts[expert]`` once for every token slot
    routed to that expert (tools/imatrix/imatrix.cpp), so within a layer this is
    a relative usage measure. The absolute totals do not equal tokens x slots
    because the imatrix hooks see only a subset of the computation - only the
    within-layer distribution is used here.
    """
    names = [t["name"] for t in read_tensor_index(path)]
    layers: dict[int, list[float]] = {}
    for name in names:
        match = _TRACE_TENSOR.match(name)
        if match:
            layers[int(match.group(1))] = read_tensor_f32(path, name)
    if not layers:
        return []
    return [layers[i] for i in sorted(layers)]


def model_layout(path: str) -> dict[str, Any]:
    """Split a GGUF model into per-expert and non-expert byte counts."""
    tensors = read_tensor_index(path)
    file_size = os.path.getsize(path)
    data_base = read_data_base(path)
    total_data = max(0, file_size - data_base)
    ordered = sorted(tensors, key=lambda t: t["offset"])
    expert_bytes = 0
    for index, tensor in enumerate(ordered):
        if index + 1 < len(ordered):
            size = max(0, ordered[index + 1]["offset"] - tensor["offset"])
        else:
            size = total_data - tensor["offset"]
        if "exps" in tensor["name"] or "expert" in tensor["name"]:
            expert_bytes += size
    return {
        "file_bytes": file_size,
        "expert_bytes": expert_bytes,
        "non_expert_bytes": max(0, file_size - expert_bytes),
    }


def _normalize(counts: list[float]) -> list[float]:
    total = sum(counts)
    return [c / total for c in counts] if total > 0 else [0.0] * len(counts)


def evaluate(
    trace: list[list[float]],
    *,
    expert_bytes: float,
    non_expert_bytes: float,
    bw_ram: float,
    bw_vram: float,
    expert_vram_bytes: float,
    kv_bytes: float = 0.0,
    active_experts: int = 1,
) -> dict[str, Any]:
    """Predict decode seconds/token for each placement policy.

    ``trace`` holds per-layer routing *shares* (they sum to 1), so the expert
    traffic per token is ``active_experts`` times the per-expert size - a token
    routes to several experts at once.
   """
    if not trace:
        return {"schema": SCHEMA, "error": "empty trace"}
    n_layers = len(trace)
    n_experts = len(trace[0])
    if not expert_bytes or not bw_ram:
        return {"schema": SCHEMA, "error": "expert size and host bandwidth are required"}

    per_layer_budget = max(0.0, expert_vram_bytes) / n_layers
    k = max(0, min(n_experts, int(per_layer_budget // expert_bytes)))

    ram = bw_ram * GB
    vram = (bw_vram or 0.0) * GB
    probs = [_normalize(layer) for layer in trace]
    orders = [
        sorted(range(n_experts), key=lambda i: probs[li][i], reverse=True)
        for li in range(n_layers)
    ]

    def seconds(resident_per_layer: list[list[bool]]) -> float:
        # Non-expert weights (attention, embeddings, output head) are read once
        # per token, not once per layer.
        total = (non_expert_bytes + kv_bytes) / ram
        for prob, resident in zip(probs, resident_per_layer):
            for p, is_resident in zip(prob, resident):
                bandwidth = vram if (is_resident and vram) else ram
                total += active_experts * p * expert_bytes / bandwidth
        return total

    def mask(order: list[int], count: int, *, worst: bool = False) -> list[bool]:
        chosen = order[-count:] if worst else order[:count]
        resident = [False] * n_experts
        for index in chosen:
            resident[index] = True
        return resident

    all_host = seconds([[False] * n_experts for _ in range(n_layers)])
    top_k = seconds([mask(order, k) for order in orders])
    bottom_k = seconds([mask(order, k, worst=True) for order in orders])

    # Expected cost of picking k experts at random. E[1/bandwidth], not
    # 1/E[bandwidth] - the difference is Jensen's inequality and it matters.
    if k and vram:
        fraction = k / n_experts
        inv_bw = fraction / vram + (1.0 - fraction) / ram
        random_k = 0.0
        for prob in probs:
            for p in prob:
                random_k += active_experts * p * expert_bytes * inv_bw
        random_k += (non_expert_bytes + kv_bytes) / ram
    else:
        random_k = all_host

    def tps(value: float) -> float | None:
        return round(1.0 / value, 2) if value > 0 else None

    covered = (
        sum(probs[li][i] for li in range(n_layers) for i in orders[li][:k]) / n_layers
        if k
        else 0.0
    )

    return {
        "schema": SCHEMA,
        "layers": n_layers,
        "experts_per_layer": n_experts,
        "experts_in_vram_per_layer": k,
        "top_k_coverage": round(covered, 4),
        "seconds_per_token": {
            "all_host": round(all_host, 6),
            "top_k": round(top_k, 6),
            "random_k": round(random_k, 6),
            "bottom_k": round(bottom_k, 6),
        },
        "tokens_per_second": {
            "all_host": tps(all_host),
            "top_k": tps(top_k),
            "random_k": tps(random_k),
            "bottom_k": tps(bottom_k),
        },
        "speedup_top_k_vs_all_host": round(all_host / top_k, 4) if top_k > 0 else None,
        "speedup_top_k_vs_random_k": round(random_k / top_k, 4) if top_k > 0 else None,
    }


def format_evaluation(result: dict[str, Any]) -> str:
    if result.get("error"):
        return f"cannot evaluate: {result['error']}"
    tps = result["tokens_per_second"]
    secs = result["seconds_per_token"]
    lines = [
        "Block promotion evaluation",
        f"  layers {result['layers']}, {result['experts_per_layer']} experts/layer, "
        f"{result['experts_in_vram_per_layer']} fit in VRAM per layer",
        f"  top-{result['experts_in_vram_per_layer']} covers "
        f"{result['top_k_coverage']:.1%} of routings",
        f"  all host   : {tps['all_host']} tok/s  ({secs['all_host'] * 1000:.1f} ms/token)",
        f"  top-K VRAM : {tps['top_k']} tok/s  ({secs['top_k'] * 1000:.1f} ms/token)"
        f"   -> {result['speedup_top_k_vs_all_host']}x vs all-host",
        f"  random-K   : {tps['random_k']} tok/s  ({secs['random_k'] * 1000:.1f} ms/token)"
        f"   -> top-K is {result['speedup_top_k_vs_random_k']}x better than chance",
        f"  worst-K    : {tps['bottom_k']} tok/s  ({secs['bottom_k'] * 1000:.1f} ms/token)",
    ]
    return "\n".join(lines)
