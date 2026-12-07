# NeuroWare — findings recorded 2026-11-15

Host: Alienware Aurora R4 — i7-4820K (4c/8t, AVX, no AVX2), 31.3 GB DDR3,
2× Quadro GP100 (sm_60, 16 GB each), NVIDIA 555.58.02, Vulkan 1.3.278,
OpenCL 3.0 (CUDA platform), OpenGL 4.6.

## Layout

```
docs/      design notes and write-ups
results/   raw measurement output, reports, machine-readable JSON
code/      the Linux test copy of the project (neuroware package + tests)
```

## The development tree

`../NeuroWare-dev/` (one level up, at the root of the stick) is the **portable
development tree** — the same project plus `models/` (3 of the 4 GGUF fixtures,
1.68 GB; `OLMoE-1B-7B-Q4_K_M.gguf` is left off and documented in
`models/README.md`) and `bin/` (Linux x86-64 llama.cpp built with CUDA), with its
own `README.md` describing the carry-between-machines workflow and a
`MANIFEST.md5`.

Start there, not here. This `NeuroWare-findings/` tree is the written record;
`NeuroWare-dev/` is the thing you actually work on.

## Headline result

The engine is a **capability-adaptive dispatch layer**, not a GTX 675MX project
and not a replacement for llama.cpp. What does not exist upstream is the layer
that measures which compute function a given machine has and picks among them at
runtime. That layer is now built and tested.

`neuroware functions` → `neuroware.functions/1`:

```
recommended : cuda
cpu       : avx=True avx2=False avx512=False fma=False  [cpuinfo-flags]
cuda      : usable  [llama-cli --list-devices]
vulkan    : usable  instance 1.2.0
opencl    : usable
opengl    : usable  4.6.0 NVIDIA 555.58.02
paths     : cuda, vulkan, opencl, opengl, cpu
```

## Findings worth keeping

1. **Probe the runtime, not the spec sheet.** `llama-cli --list-devices` reports
   two GP100s; the static `sm_75` rule says the card is unusable. The floor is a
   build default. This cost a measured 4.7× speedup earlier in the session.
2. **Vulkan features2 is unreliable on this driver.** A 1.0 instance fills
   nothing; a 1.2 instance fills Vulkan11Features but leaves Vulkan12Features
   zeroed. `vulkaninfo` says `shaderFloat16`/`shaderInt8` are true; the extension
   string reproduces `vulkaninfo` exactly. The module prefers extensions and
   records the disagreement.
3. **Vulkan and OpenCL disagree on fp16.** Vulkan exposes it; the OpenCL driver
   does not. Any single-API decision gets this wrong.
4. **GL needs `eglBindAPI(EGL_OPENGL_API)`.** Without it EGL returns an
   OpenGL ES 1.1 context — a different function set. With it, a surfaceless
   context reports a real 4.6 desktop context on a headless box.
5. **GL capabilities must be derived from the version, not the extension
   string.** In a 4.x core context, `GL_EXT_texture_integer` and
   `GL_ARB_shader_bit_encoding` are core and absent from `GL_EXTENSIONS`.
   String-only checks would rule out the best hardware.
6. **PCIe caps a streaming-weights design.** Measured host↔device 1.5 GB/s up /
   3.0 GB/s down (~4.5 GB/s combined) versus 13.45 GB/s host RAM read. Weights
   must stay resident; only activations cross the bus.
7. **Handoff dominates.** 64 MB readback = 12.0 ms vs 0.248 ms render. A plan
   that alternates device/CPU per op would run ~10× slower than CPU-only.
8. **Shader routes tie.** Same-traffic head-to-head at 268 MB of Q4 weights:
   GL compute shader 127.2 GB/s, texture fragment path 128.4 GB/s, OpenCL
   64.0 GB/s. Compute shaders are not faster on this silicon — they are cleaner
   (SSBO, no ROP write). The texture path stays the floor because it needs only
   GL 3.3. See `../NeuroWare-dev/docs/shader-paths.md`.
   *(Gotcha: a row-per-invocation compute kernel measured 3.3 GB/s because warp
   lanes read 4 KB apart — coalesce first.)*

## New this session

* `neuroware/functions.py` — `neuroware.functions/1`: per-path function
  detection (cpu/cuda/vulkan/opencl/opengl), path ranking, human + JSON output.
* `neuroware/linux_probe.py` — Vulkan device extensions and features2 chain;
  EGL/OpenGL capability probe; (Vulkan device-type ranking fix from earlier).
* `neuroware/dispatch.py` — `_pick_backend()` is feature-driven when given a
  report; `plan()` emits `path_ranking`.
* `neuroware/cli.py` — `neuroware functions` subcommand; `plan`/`run` pass the
  report through.
* `tests/test_functions.py` — 13 tests. Full suite: **100 tests, OK**.
* `docs/capability-module.md` — the module, its rules, and its honest gaps.

## Not done / next

* ~~The five planner correctness bugs~~ — **done 2026-11-15**, see
  `../NeuroWare-dev/docs/correctness-fixes.md`. Suite went 100 → 114 tests.
* No kernel yet. The GL texture Q4 path is the recommended first kernel — widest
  hardware coverage, and the project's distinctive capability.
* Power (tok/J) and PCIe link speed are not probed; both dominate on the target
  class of machine.
* Nothing has been copied back to `/mnt/project2/NeuroWare`; everything here is
  from the test copy `~/neuroware-test`.
