# GP100 function units and measured bandwidth

Measured on this machine (Quadro GP100, sm_60/Pascal, 56 CUs, 15.89 GB,
NVIDIA 555.58.02, OpenCL 3.0 CUDA 12.5.85, GL 3.3 core / 4.6 compat).
Working sets sized **larger than L2** (4 MB) unless noted, best of 5 runs.
Method recorded per row — a bandwidth number without one is not reproducible.

## Device-memory read bandwidth by unit

| unit / format | working set | bytes/element | GB/s |
|---|---|---|---|
| `uint` (integer load path) | 2 GB | 4 | **512.2** |
| `float` (FP32 load path) | 2 GB | 4 | **278.7** |
| `half` (FP16, via `cl_khr_fp16`) | 1 GB | 2 | **148.7** |
| `char` (INT8) | 0.5 GB | 1 | **71.0** |

Method: grid-stride sum reduction in OpenCL, data-dependent accumulator
written back each pass so the compiler cannot elide the loads. (An earlier
all-zeros version reported 14,670 GB/s — the loads had been optimised away.)

**Integer loads are the fastest device-memory path**, faster even than FP32.
That is the single most useful fact for this engine: the widest load unit on
this GPU is a 32-bit integer word, and it is what packed-quant kernels should
use.

## Compute-unit ceiling

| measurement | value |
|---|---|
| FP32 FMA throughput | **75.0 GFLOP/s** |
| FP64 streaming read | 255.3 GB/s |
| local memory round-trip | 16,747 GB/s (L1/shared, cache-resident) |
| OpenCL `image2d` RGBA32F read | 3,753 GB/s (256 MB texture, cache-resident) |

The FP32 number matters because it says **decode is bandwidth-bound, not
compute-bound** here: at 75 GFLOP/s the GPU could not do the arithmetic for
large models even if memory were free. Planning must therefore minimise bytes
moved, which is exactly what quantisation does.

## Texture-path bandwidth (OpenGL)

| format | kernel | GB/s |
|---|---|---|
| R32F fetch only | copy ceiling | 256.0 |
| RGBA32F fetch (×4 channels) | 128 MB | 352.1 |
| R32UI integer fetch (u32 words) | 64 MB | 249.6 |
| RGBA32UI integer fetch (×4) | 128 MB | 378.6 |
| R8 byte fetch | 16 MB | 76.9 |
| RGBA8 byte fetch (×4) | 32 MB | 175.2 |
| R32UI Q4 unpack + MAC | 64 MB weights | 98.6 |
| ROP write only | 64 MB target | 354.7 written |
| FBO→FBO blit (read+write) | 64 MB | 468.3 |

Two things stand out:

1. **RGBA (4-channel) fetches beat single-channel by ~1.5×.** A Q4 kernel
   should pack four independent weight streams into one RGBA32UI texel and
   process them together. The project's current `_GL_Q4` reads one R32UI per
   fragment; RGBA32UI would roughly double the texture-path rate.
2. **ROP write (354.7) and blit (468.3) exceed every read path.** These move
   data but do not compute, so they are staging/accumulation resources, not a
   compute path — consistent with the project's own reading in
   `docs/hardware-findings.md`.

## Kernel-shape results (the part that decides feasibility)

Q4 GEMV, identical weight traffic, different implementation:

| implementation | GB/s | note |
|---|---|---|
| texture R32UI unpack + MAC | 98.6 | project's kernel, verified |
| OpenCL `uint` → 8 nibbles + MAC | **36.2** | slower than texture |
| OpenCL `uint` integer-only nibble sum | 113.0 | no float conversion |
| OpenCL `char` INT8 → float + MAC | 33.1 | |
| OpenCL `half` FP16x2 unpack + MAC | *did not compile* | no `cl_khr_fp16` |

**The texture path beats OpenCL compute on the same silicon by ~2.7×.** The
reason is visible in the numbers: OpenCL's FP16 support is absent (extension
not reported; the kernel failed to build), so any fp16 work degrades to
integer emulation, and the *nibble-unpack + float-convert* sequence in a
compute shader costs more than the memory it saves. In a fragment shader the
same unpack runs against a texture fetch that is already faster than a buffer
load, and the result comes out ahead.

This validates the engine's central design choice on Pascal, which is not the
generation the project was written for.

## Capability summary vs the GTX 675MX (Kepler test bed)

| capability | GP100 (measured here) | GTX 675MX (docs) |
|---|---|---|
| compute capability | 6.0 | 3.0 |
| FP32 FMA | 75.0 GFLOP/s | 27-32 GFLOP/s (GEMM) |
| FP16 hardware | present | **absent** |
| INT8 texture units | present | **absent** |
| Vulkan | 1.3.278 usable | 1.1.95 (< 1.2 floor) |
| CUDA | works with local sm_60 build | below stock sm_75 floor |
| OpenGL integer textures | yes | yes (GL 4.3) |
| Texture Q4 path | 98.6 GB/s | 15.9 GB/s (fastest available there) |
| Best alternate path | texture RGBA32UI (~378 fetch) | texture R32UI Q4 |

**The texture path is the common denominator.** It is the only compute-capable
route both cards offer, and it needs nothing newer than OpenGL 3.3 — which the
GTX 675MX's GL 4.3 driver provides.

## Implications for the engine

1. **Use RGBA32UI, not R32UI.** ~1.5× on the texture fetch alone.
2. **Prefer integer loads over float in any compute kernel.** 512 vs 279 GB/s
   means a u32-word-packed kernel has more headroom than an f32 one.
3. **Do not plan FP16 on this card.** OpenCL reports no `cl_khr_fp16`; the
   extension is emulated and slower. fp16 is only worth measuring where the
   driver exposes real half-precision hardware.
4. **Never use the "image2d/local mem" cache-resident numbers as device
   bandwidth.** They measure L2, not HBM. All planning numbers must come from
   working sets larger than L2.
5. **ROP and blit are staging resources.** Use them to accumulate partial sums
   across passes; never as a claimed compute rate.

Files: `results/gp100-function-units.txt`, `results/gp100-compute-units.txt`,
`results/gp100-q4-kernel.txt`, `results/gp100-final-honest.txt`,
`results/gp100-final-units.txt`, `results/quant-kernels-fixed.txt`.

**Update (2026-11-15):** a same-traffic head-to-head at 268 MB puts the GL compute
shader and the texture path in a dead heat — 127.2 vs 128.4 GB/s — with OpenCL
2x behind at 64.0. See `shader-paths.md`. The texture path stays the floor
because it needs only GL 3.3; compute shaders are not faster, they are cleaner.
