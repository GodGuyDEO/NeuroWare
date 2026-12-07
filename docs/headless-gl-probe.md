# Headless GL: the probe, not the hardware, said "no GPU"

*Measured 2026-11-17 on `Dell M11x R2` (hostname `debian-host`) — the machine that
produced `results/machines/Dell M11x R2-20261117T044445Z/`.*

## The claim that was wrong

`neuroware functions` reported:

```
opengl    : unusable  eglInitialize failed
```

and `core/engine.cpp` printed `GL device unavailable: eglInitialize failed`.
Read as a hardware verdict, that says *this machine has no usable OpenGL*.
It does not: it says the probe could not open the **default display**.

Both call `eglGetDisplay(EGL_DEFAULT_DISPLAY)` — `core/engine.cpp:921` and
`neuroware/linux_probe.py:653`. This box is headless (no `DISPLAY`, no
Wayland), so there is no default display, and `eglInitialize` fails before a
single device is looked at. The `moderngl`/`glcontext` probes fail the same
way (`XOpenDisplay: cannot open display`), so every GL measurement in
`tools/precision_paths.py`, `shader_paths.py` and `diag_compute_paths.py` is
blocked by the same thing.

## What the hardware actually is

`tools/gl-device-enum.py` (added this cycle; stdlib `ctypes`, read-only)
enumerates EGL devices explicitly and asks each for the highest **core**
context it will grant:

| device | EGL | highest core | renderer |
|---|---|---|---|
| 0 | 1.5 | none | Mesa Intel(R) HD Graphics (ILK) — compatibility-only, GL 2.1 |
| 1 | 1.5 | **3.3** | NVA3 — GeForce GT 335M, nouveau |
| 2 | 1.5 | **4.6** | llvmpipe (LLVM 19.1.7) — software |

Raw: `results/gl-devices-m11xr2.txt` / `.json`, and the same output inside the
machine record.

So there are two real GPUs — both below the engine's floor — plus a software
rasteriser that satisfies it. `opengl: unusable` was the right
**recommendation** (llvmpipe is not worth planning against) but the wrong
**reason**, and the reason is what the planner records.

## The engine's effective floor is 4.6, not 4.3

`AGENT-PROJECT-PROMPT.md` and `docs/engine.md` say the floor is GL 4.3
(compute shaders, SSBO, `glDispatchCompute`). The shaders need only 4.3, but
`core/engine.cpp:938-939` requests the context as `EGL_CONTEXT_MAJOR 4 /
MINOR 6 / CORE`. EGL does not downgrade a request: a driver exposing exactly
4.3, 4.4 or 4.5 fails `eglCreateContext`, and the engine reports
`eglCreateContext(4.6 core) failed`. Every card in the measured fleet happens
to report 4.6.0, which is why it has never bitten.

**Effective floor: 4.6 core.** Either request the lowest version the shaders
need (try 4.6, fall back to 4.3), or correct the documented floor. This is the
same class of error as the `sm_75` CUDA "floor" — a request, not a property.

## Consequences

- Any headless Linux box — server, SSH session, CI runner — is reported
  CPU-only regardless of its GPU.
- A 4.3–4.5 dGPU is refused even though the code could run on it.
- `opengl: unusable` cannot be read as a hardware statement until the probe
  enumerates devices.

## Fix direction (open item, not done)

1. `neuroware/linux_probe.py`: enumerate EGL devices as
   `tools/gl-device-enum.py` does, and report a per-device GL level. Keep the
   default-display attempt for the "primary display" answer.
2. `core/engine.cpp`: try 4.6 core, fall back to 4.5/4.3; on a headless host
   select a device (`EGL_EXT_platform_device`) or the Mesa surfaceless
   platform instead of `EGL_DEFAULT_DISPLAY`.
3. Record *which* device answered, not just the version — a `GL_VERSION`
   string is evidence for one renderer only (already a standing pitfall).
4. The `moderngl` probes need the same treatment; until then their failure on
   a headless box is a probe limitation, not a hardware result.
