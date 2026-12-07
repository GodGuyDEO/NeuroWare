"""Measure what each memory tier is actually worth, in bytes per second.

Capacity tells you what fits; bandwidth tells you what it costs. Autoregressive
decode reads a model's weights roughly once per token, so for a tier holding W
bytes of weights:

    tokens/second = tier_bandwidth_bytes_per_second / W

That single number decides whether offloading to an accelerator is worth doing.
A slow accelerator is worse than none - it adds a host round-trip per layer and
moves bytes more slowly than main memory would.

Every measurement states its method, because a bandwidth number without one is
not reproducible. Anything that cannot be measured (no numpy, no onnxruntime,
no file) is reported as ``None`` with a reason rather than guessed at.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

GB = 1024**3

SCHEMA = "neuroware.bandwidth/1"


def _best_of(fn: Callable[[], float], repeat: int = 3) -> float:
    """Run ``fn`` and return the best (highest bandwidth) result."""
    best = 0.0
    for _ in range(repeat):
        try:
            value = float(fn())
        except Exception:  # noqa: BLE001 - a probe must never raise
            return 0.0
        if value > best:
            best = value
    return best


# ---------------------------------------------------------------------------
# RAM
# ---------------------------------------------------------------------------


def ram_streaming_gb_s(size_gb: float = 0.5, threads: int | None = None) -> tuple[float | None, str]:
    """Streaming read of a buffer larger than last-level cache.

    The buffer is summed in slices across threads, which is a pure read: the
    arithmetic is trivial next to the memory traffic.
    """
    try:
        import numpy as np
    except ImportError:
        return None, "numpy not available (pip install numpy)"

    count = max(1, int(size_gb * GB // 4))
    buffer = np.ones(count, dtype=np.float32)
    workers = max(1, int(threads or os.cpu_count() or 4))
    chunk = max(1, count // workers)

    def read_slice(index: int) -> float:
        start = index * chunk
        stop = count if index == workers - 1 else start + chunk
        return float(buffer[start:stop].sum())

    def run() -> float:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(read_slice, range(workers)))
        return buffer.nbytes / (time.perf_counter() - start) / GB

    # Warm the allocation, then take the best of a few passes.
    read_slice(0)
    value = _best_of(run, repeat=3)
    if value <= 0:
        return None, "measurement failed"
    return round(value, 2), f"parallel streaming read, {size_gb:g} GB, {workers} threads"


# ---------------------------------------------------------------------------
# VRAM
# ---------------------------------------------------------------------------


def vram_streaming_gb_s(
    sizes_mb: tuple[float, ...] = (16.0, 64.0, 256.0),
) -> dict[str, Any]:
    """Batch-1 matmul against a VRAM-resident weight matrix - the decode shape.

    DirectML is used because it is the only API that can drive this GPU (see
    ``backends.py``). Both a small and a large matrix are measured: the small
    one is dominated by per-call overhead, which is itself the honest answer for
    small models.
    """
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import helper, TensorProto
    except ImportError as exc:
        return {"available": False, "reason": f"missing dependency: {exc.name}"}

    results: list[dict[str, Any]] = []
    for size_mb in sizes_mb:
        k = max(64, int((size_mb * 1024 * 1024 / 4) ** 0.5))
        n = k
        weight_bytes = k * n * 4
        try:
            x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, k])
            y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, n])
            w_init = helper.make_tensor(
                "W", TensorProto.FLOAT, [k, n],
                np.random.randn(k, n).astype(np.float32).tobytes(), raw=True,
            )
            graph = helper.make_graph(
                [helper.make_node("MatMul", ["X", "W"], ["Y"])], "gemv", [x_info], [y_info], [w_init]
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
            model.ir_version = 8
            session = ort.InferenceSession(
                model.SerializeToString(), providers=["DmlExecutionProvider"]
            )
            x = np.random.randn(1, k).astype(np.float32)

            def run() -> float:
                start = time.perf_counter()
                session.run(None, {"X": x})
                return weight_bytes / (time.perf_counter() - start) / GB

            run()  # warm up (kernel compilation, first-touch)
            value = _best_of(run, repeat=5)
        except Exception as exc:  # noqa: BLE001
            results.append(
                {"weight_mb": round(weight_bytes / 1024 / 1024, 1), "gb_s": None, "error": str(exc)}
            )
            continue
        results.append(
            {
                "weight_mb": round(weight_bytes / 1024 / 1024, 1),
                "gb_s": round(value, 2),
                "error": None,
            }
        )

    best = max((r["gb_s"] for r in results if r["gb_s"]), default=0.0)
    return {
        "available": True,
        "method": "DirectML batch-1 matmul (decode shape), fp32",
        "by_size": results,
        "gb_s": round(best, 2) if best else None,
    }


# ---------------------------------------------------------------------------
# disk
# ---------------------------------------------------------------------------


def disk_read_gb_s(path: str, size_gb: float = 0.5) -> tuple[float | None, str]:
    """Sequential read of ``path`` (or a scratch file), in chunks."""
    target = None
    if path and os.path.exists(path):
        target = path
    else:
        scratch = os.path.join(os.environ.get("TMPDIR", "."), "neuroware-disk-probe.bin")
        with open(scratch, "wb") as fh:
            fh.write(b"\0" * int(size_gb * GB))
        target = scratch

    chunk = 8 * 1024 * 1024
    total = 0

    def run() -> float:
        nonlocal total
        total = 0
        start = time.perf_counter()
        with open(target, "rb") as fh:
            while True:
                data = fh.read(chunk)
                if not data:
                    break
                total += len(data)
        return total / (time.perf_counter() - start) / GB

    value = _best_of(run, repeat=2)
    if value <= 0:
        return None, "measurement failed"
    note = "sequential read, may be served from the OS page cache"
    if target != path:
        note += " (scratch file)"
    return round(value, 2), note


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def measure_bandwidth(model_path: str | None = None, disk_size_gb: float = 0.5) -> dict[str, Any]:
    """Measure every tier this machine has. Never raises."""
    ram, ram_method = ram_streaming_gb_s()
    vram = vram_streaming_gb_s()
    disk, disk_method = disk_read_gb_s(model_path or "", size_gb=disk_size_gb)

    return {
        "schema": SCHEMA,
        "ram": {"gb_s": ram, "method": ram_method},
        "vram": vram,
        "disk": {"gb_s": disk, "method": disk_method},
    }


def predict_decode_tps(model_gb: float, bandwidth_gb_s: float | None) -> float | None:
    """Tokens per second if every weight byte is read once per token."""
    if not bandwidth_gb_s or not model_gb:
        return None
    return round(bandwidth_gb_s / model_gb, 2)


def format_bandwidth(report: dict[str, Any]) -> str:
    lines = ["NeuroWare bandwidth"]
    ram = report["ram"]
    lines.append(
        f"  ram   : {ram['gb_s'] if ram['gb_s'] is not None else 'n/a'} GB/s   ({ram['method']})"
    )
    vram = report["vram"]
    if vram.get("available"):
        lines.append(f"  vram  : {vram.get('gb_s') or 'n/a'} GB/s   ({vram['method']})")
        for row in vram.get("by_size", []):
            value = f"{row['gb_s']} GB/s" if row["gb_s"] else f"failed: {row['error']}"
            lines.append(f"           - {row['weight_mb']:>7.1f} MB weight -> {value}")
    else:
        lines.append(f"  vram  : n/a   ({vram.get('reason')})")
    disk = report["disk"]
    lines.append(
        f"  disk  : {disk['gb_s'] if disk['gb_s'] is not None else 'n/a'} GB/s   ({disk['method']})"
    )
    return "\n".join(lines)
