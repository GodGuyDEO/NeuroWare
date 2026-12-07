# NeuroWare as a capability-adaptive engine

Corrected framing: this is **not** a GTX 675MX project, and it is **not** a
plugin for llama.cpp. NeuroWare is an **inference engine in its own right** —
it loads a model, runs the forward pass, manages the KV cache and sampling, and
selects its compute function per machine from whatever that machine actually
offers. llama.cpp is used as a **reference** (for validating numerics and for
the op/GGUF semantics), never as a runtime dependency.

The M17x was one sample, not the target.

That changes the core engineering object. The planner is not choosing between
"CPU" and "GPU" — it is choosing among a **menu of function units**, and the
menu differs per machine.

---

## The capability menu, and how to detect each entry

| compute function | detection | portability |
|---|---|---|
| CUDA (any arch) | `nvmlDeviceGetCapability`, or just `--list-devices` | needs runtime present |
| Vulkan shaderFloat16 / shaderInt8 | `vkGetPhysicalDeviceFeatures` | portable via loader |
| OpenCL C version | `CL_DEVICE_OPENCL_C_VERSION` | portable |
| `cl_khr_fp16` | device extensions string | portable |
| `cl_khr_fp64` | device extensions string | portable |
| GL integer textures | `GL_EXT_texture_integer` in ctx.extensions | portable |
| GL bit ops | `GL_ARB_shader_bit_encoding` | portable |
| GL fp64 shaders | `GL_ARB_gpu_shader_fp64` | portable |
| texture size limit | `GL_MAX_TEXTURE_SIZE` | portable |
| PCIe link speed | NVML / `lspci -v` | platform-specific |
| power draw | NVML / intel-rapl | platform-specific |

**Every one of these is queryable at runtime without vendor toolkits** (except
power and PCIe link speed). No capability needs to be assumed from a model name.

## What the current probe misses

Measured on this machine, the difference between what exists and what is reported:

| capability | actually available | NeuroWare reports |
|---|---|---|
| OpenCL C version | OpenCL C 1.2 | not queried |
| `cl_khr_fp64` | **YES** | not reported |
| `cl_khr_3d_image_writes` | **YES** | not reported |
| `cl_khr_int64_base_atomics` | **YES** | not reported |
| `cl_khr_fp16` | no | (correctly absent) |
| GL integer textures | YES | not reported |
| GL bit ops | YES | not reported |
| GL fp64 shaders | YES | not reported |
| `GL_MAX_TEXTURE_SIZE` | 32768 | not reported |
| Vulkan shaderFloat16 | **true** | not reported |
| Vulkan shaderInt8 | **true** | not reported |
| Vulkan storageBuffer16Bit/8Bit | **true** | not reported |

So the probe answers *"what hardware is here"* but not *"what can it do"*. For a
capability-adaptive engine those are different questions, and only the second
one drives the choice.

Note the practical consequence on this box: Vulkan exposes **shaderFloat16,
shaderInt8 and 8/16-bit storage** — everything needed for a modern low-precision
backend — while the *OpenCL* driver reports no fp16 at all. A decision made from
OpenCL alone would wrongly rule this card out of fp16 work.

---

## The selection algorithm

The engine should pick the first working option from an ordered preference list,
measuring rather than assuming. Suggested order (fastest-first where measurable):

```
1. CUDA            if the runtime reports usable devices (probe --list-devices)
2. Vulkan          if shaderFloat16/shaderInt8 supported and >= 1.2
3. OpenCL          if cl_khr_fp16 present  -> use half precision
                   else                     -> use int8/u32 packed paths
4. OpenGL texture  always available; use RGBA32UI + integer unpack
                   (needs GL_EXT_texture_integer + bit_encoding only)
5. CPU             fallback; SIMD width from /proc/cpuinfo flags
```

Rules derived from measurement:

- **Probe the runtime, never the spec sheet.** `sm_75` is a build default, not a
  property; this box's stock-rule verdict ("CUDA blocked") was wrong and cost a
  measured 4.7× speedup.
- **Vulkan features beat OpenCL extensions** when both exist — Vulkan reported
  fp16 where OpenCL did not.
- **OpenGL integer texture is the floor**: it needs nothing newer than GL 3.0,
  so it is the universal last resort before CPU.
- **Measure bandwidth per chosen path** with a kernel that actually computes
  (a copy is not a GEMV), then plan against that number.
- **Plan for energy, not just speed**, when the machine is mobile/thermal-limited:
  tok/J alongside tok/s.

## Architecture that follows from this

Three layers, each independently useful:

```
┌─────────────────────────────────────────────────────────┐
│  capability probe   →  functions.json (what can be done) │
├─────────────────────────────────────────────────────────┤
│  path dispatcher    →  picks CUDA/Vulkan/OpenCL/GL/CPU   │
├─────────────────────────────────────────────────────────┤
│  kernels            →  one per selected path             │
└─────────────────────────────────────────────────────────┘
```

The probe is new work (~200 lines, mostly already validated in
`linux_probe.py`). The dispatcher is a small modification to the existing
`_pick_backend()` — it currently returns a single string and assumes CUDA >
Vulkan > CPU, which is the part that needs to become feature-driven.

The kernels are the substantial part, and here the right scope is **one kernel
per precision class, not per GPU**:

| kernel | precision | used by |
|---|---|---|
| Vulkan compute Q4 | int8/fp16 storage | modern GPUs with Vulkan ≥ 1.2 |
| OpenCL packed-u32 Q4 | int only | OpenCL without fp16 |
| GL texture RGBA32UI Q4 | int only | everything back to GL 3.0 |
| CPU AVX/AVX2 | whatever fits | fallback |

These share the same host-side interface — **NeuroWare's own device
abstraction** (`core/device.h`), *not* llama.cpp's `ggml_backend_i`. Keeping the
interface ours is what makes the engine independent; llama.cpp is a reference
for numerics and file-format semantics only. See `docs/engine.md`.

## What is genuinely novel here

Not the individual kernels — Vulkan and OpenCL backends for llama.cpp already
exist upstream. What does not exist is the **dispatch layer that measures and
chooses among them at runtime**, including falling back to a texture path on
hardware the mainstream runtimes refuse. That layer is:

- ~400 lines of probing
- ~200 lines of dispatch
- a capability report (`neuroware.functions/1`) that can be diffed between
  machines like the existing profile

and it is the piece that makes the engine adaptive rather than merely another
backend.

## Recommended order of work

1. **Extend the probe to enumerate functions** (the table above). This is the
   foundation; everything else depends on knowing what the machine can do.
2. **Emit a `neuroware.functions/1` report** and add it to `plan` output, so the
   chosen path is explainable rather than asserted.
3. **Make `_pick_backend()` feature-driven**: replace the static CUDA>Vulkan>CPU
   ordering with a measured preference over whatever the functions report.
4. **Fix the five correctness bugs** (off-by-one, `.exe` preference,
   `format_bench`, GGUF reader, Vulkan `max(apiVersion)`).
5. **Then** write kernels, starting with the GL texture Q4 path since it has the
   widest hardware coverage and is the project's distinctive capability.

Files: `results/capability-detection-surface.txt`, `results/detected-vs-reported.txt`.
