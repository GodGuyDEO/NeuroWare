"""Portable benchmark: what can this machine do, and which path wins?

Runs every measurement that has its dependencies available and records the
method next to each number. A benchmark you cannot reproduce is not a
benchmark, so nothing here is estimated: a path that cannot be measured is
reported as absent, with the reason.

The report is a single JSON document (``neuroware.bench/1``) so two machines can
be compared field by field rather than by reading prose.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable

from .bandwidth import disk_read_gb_s, ram_streaming_gb_s, vram_streaming_gb_s

GB = 1024**3
SCHEMA = "neuroware.bench/1"


def _path(available: bool, gb_s: float | None, method: str, reason: str | None = None) -> dict:
    return {"available": available, "gb_s": gb_s, "method": method, "reason": reason}


# ---------------------------------------------------------------------------
# OpenGL texture paths
# ---------------------------------------------------------------------------

_GL_VERT = "#version 330\nin vec2 in_pos;\nvoid main() { gl_Position = vec4(in_pos, 0.0, 1.0); }"

_GL_FETCH = """
#version 330
uniform sampler2D tex;
out vec4 o;
void main() { o = vec4(texelFetch(tex, ivec2(gl_FragCoord.xy), 0).r); }
"""

_GL_Q4 = """
#version 330
uniform usampler2D w;
uniform sampler2D x;
out vec4 o;
void main() {
    ivec2 p = ivec2(int(gl_FragCoord.x), int(gl_FragCoord.y));
    uint word = texelFetch(w, p, 0).r;
    float acc = 0.0;
    for (int k = 0; k < 8; k++) {
        float wv = float((word >> (k * 4)) & 0xFu);
        float xv = texelFetch(x, ivec2(p.x * 8 + k, 0), 0).r;
        acc += wv * xv;
    }
    o = vec4(acc);
}
"""


def _gl_setup() -> tuple[Any, Any] | tuple[None, str]:
    try:
        import moderngl
    except ImportError:
        return None, "moderngl not installed (pip install moderngl)"
    try:
        return moderngl.create_standalone_context(), None
    except Exception as exc:  # noqa: BLE001
        return None, f"no OpenGL context: {exc}"


def path_opengl() -> dict:
    """Texture fetch, one 32-bit texel per fragment."""
    ctx, reason = _gl_setup()
    if ctx is None:
        return _path(False, None, "OpenGL texture fetch", reason)
    try:
        side = 4096
        import numpy as np

        data = np.random.rand(side * side).astype(np.float32)
        tex = ctx.texture((side, side), 1, data.tobytes(), dtype="f4")
        target = ctx.texture((side, side), 1)
        fbo = ctx.framebuffer([target])
        prog = ctx.program(vertex_shader=_GL_VERT, fragment_shader=_GL_FETCH)
        quad = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], dtype=np.float32).tobytes())
        vao = ctx.simple_vertex_array(prog, quad, "in_pos")
        fbo.use()
        tex.use(location=0)
        vao.render()
        ctx.finish()
        # Warm the device before timing: on an idle GPU the clocks have not
        # ramped and the first invocation measured ~10x low (18.1 vs 264.6 GB/s
        # on a TITAN X). This is clock ramp, not shader compilation.
        t_warm = time.perf_counter()
        while time.perf_counter() - t_warm < 2.0:
            fbo.use()
            tex.use(location=0)
            vao.render()
            ctx.finish()
        best = float("inf")
        for _ in range(5):
            start = time.perf_counter()
            fbo.use()
            tex.use(location=0)
            vao.render()
            ctx.finish()
            best = min(best, time.perf_counter() - start)
        read = side * side * 4
        return _path(
            True, round(read / best / 1e9, 1),
            f"OpenGL texture fetch, {side}x{side} R32F, one texel per fragment",
        )
    except Exception as exc:  # noqa: BLE001
        return _path(False, None, "OpenGL texture fetch", f"probe failed: {exc}")


def path_opengl_q4() -> dict:
    """A real Q4 GEMV: unpack eight nibbles and accumulate, per fragment."""
    ctx, reason = _gl_setup()
    if ctx is None:
        return _path(False, None, "OpenGL Q4 GEMV (texture path)", reason)
    try:
        import numpy as np

        side = 4096
        words = np.random.randint(0, 2**32, side * side, dtype=np.uint64).astype(np.uint32)
        w_tex = ctx.texture((side, side), 1, words.tobytes(), dtype="u4")
        x_tex = ctx.texture((side * 8, 1), 1,
                            np.random.randn(side * 8).astype(np.float32).tobytes(), dtype="f4")
        target = ctx.texture((side, side), 1)
        fbo = ctx.framebuffer([target])
        prog = ctx.program(vertex_shader=_GL_VERT, fragment_shader=_GL_Q4)
        quad = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], dtype=np.float32).tobytes())
        vao = ctx.simple_vertex_array(prog, quad, "in_pos")
        fbo.use()
        w_tex.use(location=0)
        x_tex.use(location=1)
        vao.render()
        ctx.finish()
        # Warm the device before timing (see path_opengl).
        t_warm = time.perf_counter()
        while time.perf_counter() - t_warm < 2.0:
            fbo.use()
            w_tex.use(location=0)
            x_tex.use(location=1)
            vao.render()
            ctx.finish()
        best = float("inf")
        for _ in range(5):
            start = time.perf_counter()
            fbo.use()
            w_tex.use(location=0)
            x_tex.use(location=1)
            vao.render()
            ctx.finish()
            best = min(best, time.perf_counter() - start)
        read = side * side * 4
        return _path(
            True, round(read / best / 1e9, 1),
            "OpenGL Q4 GEMV: unpack 8 nibbles + MAC per 32-bit texel, layout-matched",
        )
    except Exception as exc:  # noqa: BLE001
        return _path(False, None, "OpenGL Q4 GEMV (texture path)", f"probe failed: {exc}")


# ---------------------------------------------------------------------------
# OpenCL paths
# ---------------------------------------------------------------------------

_CL_SRC = """
__kernel void readf(__global const float *x, __global float *out, const int n) {
    const int gid = get_global_id(0);
    const int gs = get_global_size(0);
    float acc = 0.0f;
    for (int i = gid; i < n; i += gs) acc += x[i];
    out[gid] = acc;
}
"""


def path_opencl() -> dict:
    """OpenCL global-memory read - the compute path, for comparison with DirectML."""
    try:
        import numpy as np
        import pyopencl as cl
    except ImportError as exc:
        return _path(False, None, "OpenCL global read", f"missing dependency: {exc.name}")

    try:
        device = cl.get_platforms()[0].get_devices()[0]
        ctx = cl.Context([device])
        queue = cl.CommandQueue(ctx)
        kernel = cl.Program(ctx, _CL_SRC).build().readf
        n = 64 * 1024 * 1024
        buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                        hostbuf=np.zeros(n * 4, dtype=np.uint8))
        out = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, 4096 * 4)
        kernel(queue, (4096,), (128,), buf, out, np.int32(n))
        queue.finish()
        best = float("inf")
        for _ in range(5):
            start = time.perf_counter()
            kernel(queue, (4096,), (128,), buf, out, np.int32(n))
            queue.finish()
            best = min(best, time.perf_counter() - start)
        del ctx
        return _path(
            True, round(n * 4 / best / 1e9, 1),
            f"OpenCL {device.name} global read, 256 MB, grid-stride reduction",
        )
    except Exception as exc:  # noqa: BLE001
        return _path(False, None, "OpenCL global read", f"probe failed: {exc}")


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

#: Paths that can do arithmetic on what they read, fastest to slowest by how
#: much of the pipeline they use. Copies and pure writes are not in this list.
COMPUTE_PATHS = ("opengl_q4", "opengl", "opencl", "directml")


def run_bench(model_path: str | None = None, disk_size_gb: float = 0.5) -> dict[str, Any]:
    """Measure every path this machine can run. Never raises."""
    ram, ram_method = ram_streaming_gb_s()
    disk, disk_method = disk_read_gb_s(model_path or "", size_gb=disk_size_gb)
    vram = vram_streaming_gb_s()

    paths: dict[str, Any] = {
        "ram": _path(ram is not None, ram, ram_method,
                     None if ram else ram_method),
        "disk": _path(disk is not None, disk, disk_method,
                      None if disk else disk_method),
        "directml": _path(
            bool(vram.get("available") and vram.get("gb_s")),
            vram.get("gb_s"),
            vram.get("method") or "DirectML batch-1 matmul",
            None if vram.get("gb_s") else vram.get("reason") or "no DirectML device",
        ),
        "opencl": path_opencl(),
        "opengl": path_opengl(),
        "opengl_q4": path_opengl_q4(),
    }

    host = paths["ram"]["gb_s"]
    raw_name, raw_rate = None, None
    for name in COMPUTE_PATHS:
        rate = paths[name]["gb_s"]
        if rate and rate > (raw_rate or 0):
            raw_name, raw_rate = name, rate

    # A copy is not a GEMV. The Q4 kernel does the unpack and the MAC, so it is
    # the honest number to plan against; fall back to the raw best if absent.
    realistic_name = "opengl_q4" if paths["opengl_q4"]["gb_s"] else raw_name
    realistic_rate = paths[realistic_name]["gb_s"] if realistic_name else None

    if host and realistic_rate:
        ceiling = round(realistic_rate / host, 2)
        if realistic_name == "ram":
            verdict = "no accelerator path is faster than host memory"
        elif ceiling < 1.1:
            verdict = (f"{realistic_name} measures only {ceiling}x host memory - not "
                       "worth the round-trip; plan for host")
        else:
            verdict = (f"{realistic_name} measures {ceiling}x host memory. That "
                       "already includes the cost of unpacking and the MAC, so it "
                       "is the number to plan against - not the copy rate.")
    else:
        ceiling = None
        verdict = "not enough measured paths to choose one"

    return {
        "schema": SCHEMA,
        "paths": paths,
        "host_gb_s": host,
        "best_raw_path": raw_name,
        "best_raw_gb_s": raw_rate,
        "realistic_path": realistic_name,
        "realistic_gb_s": realistic_rate,
        "bandwidth_ceiling": ceiling,
        "verdict": verdict,
        "note": ("the ceiling is bandwidth only. A copy reached "
                 f"{raw_rate if raw_rate else 'n/a'} GB/s while the Q4 GEMV that does "
                 f"real work reached {realistic_rate if realistic_rate else 'n/a'} GB/s - "
                 "plan against the lower one."),
    }


def _num(value: Any, suffix: str = "") -> str:
    """Render a possibly-absent metric without printing None or 0.0."""
    return "n/a" if value is None else f"{value}{suffix}"


def format_bench(report: dict[str, Any]) -> str:
    lines = ["NeuroWare bench", f"  {'path':12s} {'GB/s':>8s}  method"]
    for name, path in report["paths"].items():
        rate = _num(path["gb_s"])
        lines.append(f"  {name:12s} {rate:>8s}  {path['method']}")
        if not path["available"] and path.get("reason"):
            lines.append(f"    -> {path['reason']}")
    lines.append("")
    lines.append(f"  host memory       : {_num(report['host_gb_s'])} GB/s")
    lines.append(
        f"  best raw path     : {_num(report['best_raw_path'])} "
        f"({_num(report['best_raw_gb_s'])} GB/s) - a copy, not compute"
    )
    lines.append(
        f"  realistic path    : {_num(report['realistic_path'])} "
        f"({_num(report['realistic_gb_s'])} GB/s) - does the unpack and MAC"
    )
    lines.append(f"  bandwidth ceiling : {_num(report['bandwidth_ceiling'])}x")
    lines.append(f"  verdict           : {report['verdict']}")
    lines.append(f"  note              : {report['note']}")
    return "\n".join(lines)
