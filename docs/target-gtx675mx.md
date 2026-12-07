# The GTX 675MX as the primary target

Correction to the framing: the GTX 675MX was chosen *first*, deliberately, and
for reasons that are not incidental — they are the design specification. The
GP100 measurements are a **proxy**, useful only insofar as they transfer.

| constraint | why it shapes the design |
|---|---|
| old age (GK106, sm_30, 2012) | no CUDA ≥ sm_75, no Vulkan ≥ 1.2, no fp16, no int8 |
| limited power | GPU is power- and thermals-capped; sustained clocks far below TDP |
| low VRAM (2 GB) | the model does **not** fit on device; most weights stream from host RAM |
| handy | one machine, real measurements, no emulation |

**Measured 2026-11-16 on the actual machine** (`GodGuy@192.0.2.40`, Windows 10
Pro 19045, i7-2960XM, 32 GB): the card is a **GeForce GTX 670MX** (3 GB, driver
418.96) — not the 675MX this document names, matching `docs/hardware-findings.md`
rather than the title. `tools/glprobe-win.ps1` reports:

```
GL_VERSION   : 4.6.0 NVIDIA 418.96
GL_RENDERER  : GeForce GTX 670MX/PCIe/SSE2
ARB_compute_shader               : True
ARB_shader_storage_buffer_object : True
EXT_texture_integer              : True
```

So the earlier "limited functions — every path must be GL 3.x / integer-texture
based" was wrong: this card exposes **OpenGL 4.6 with compute shaders**, which is
what `core/engine.cpp` needs. The GL compute-shader path should start here
unchanged. Probe the runtime, not the spec sheet — the vendor spec said 4.1.

The GP100 is none of these things: it has working CUDA, 16 GB of VRAM, a 400 W
board and no power limit. Conclusions drawn on it transfer only qualitatively.

---

## The measurement that changes the design

**Host ↔ device bandwidth (PCIe):**

| transfer | upload | download | combined |
|---|---|---|---|
| 64 MB | 1.52 GB/s | 2.87 GB/s | 4.39 GB/s |
| 256 MB | 1.53 GB/s | 3.02 GB/s | 4.55 GB/s |
| 1024 MB | 1.51 GB/s | 3.04 GB/s | 4.56 GB/s |

Measured on this box's PCIe 3.0 ×16 link. The M17x R3's GTX 675MX sits on PCIe
2.0/3.0 ×16, so expect **~4-6 GB/s** there — the same order.

### What this means for "pool in system RAM, GPU as accelerator"

The project's core idea is that the GPU doesn't need to hold the model, only
enough of it to keep the host from being the bottleneck. That idea runs straight
into this number.

Compare the tiers on the target-class hardware:

| tier | measured | source |
|---|---|---|
| host RAM read | 13.45 GB/s | `docs/hardware-findings.md`, M17x R3 |
| PCIe round-trip (combined) | ~4.5 GB/s here; expect ~4-6 there | measured here |
| texture Q4 path (Kepler) | 15.9 GB/s effective | `docs/hardware-findings.md` |

If weights must cross PCIe **each token**, the link caps throughput at
~4.5 GB/s — *below* the host RAM read rate of 13.45 GB/s. Streaming weights
across PCIe would make the GPU path **slower than CPU-only**. This is the single
most important number for the design, and it has nothing to do with kernel
quality.

### Therefore: only the working set may cross the bus

The design must be:

```
device-resident : the layer(s) currently computing, held as textures
host-resident   : everything else, in RAM
per token       : activations cross once (a few KB), never weights
```

With a 2 GB card and, say, a 3.9 GB OLMoE model, roughly half the weights can be
resident. The rest must either be re-streamed per token (fatal, per above) or
computed on the CPU (fine — that is the existing llama.cpp behaviour).

This makes the placement problem sharper than "which tier": it is **which layers
to keep resident**, minimising PCIe traffic per token. A layer resident on device
costs its activation size per token; a layer left on host costs its weight bytes
per token over RAM. Choose the side with the cheaper per-token cost.

| layer of size W | device cost/token | host cost/token |
|---|---|---|
| resident on GPU | ~activation (KB) + compute | — |
| left on CPU | W bytes over PCIe if streamed | W bytes over RAM |

At 13.45 GB/s RAM vs ~4.5 GB/s PCIe, **a layer is cheaper to compute on the CPU
than to stream across PCIe** unless the GPU can also reuse it many times per
token (batching) or the compute saving outweighs the transfer.

## Power: the second constraint

The user listed limited power as a defining property. On a thermals-limited
mobile GPU, the relevant metric is **tokens per joule**, not tokens per second.
That changes which path wins:

| path | characteristic |
|---|---|
| CPU AVX (i7-2960XM) | ~25 W for the package, AVX but no AVX2/FMA |
| GPU texture path | GK106 at maybe 30-50 W sustained under laptop cooling |
| GPU via PCIe streaming | adds link power AND link time |

A texture path that wins on bandwidth can lose on energy if it keeps the GPU at
high clock doing work the CPU could have done more efficiently. **This must be
measured on the target machine**, because power draw is not inferable from the
GP100.

Concretely: add a power metric to `bench`. On Linux that is
`/sys/class/powercap/intel-rapl:0/energy_uj`; on Windows, NVML's
`nvmlDeviceGetPowerUsage`. Then report **tok/J** alongside tok/s. For a
battery- or thermals-limited machine this is the number that decides.

## Revised priorities for the GTX 675MX

1. **Measure PCIe and power on the actual M17x R3.** Both are cheap, both are
   decisive, and neither transfers from this box. If PCIe is ~4 GB/s, the
   "stream weights" variant of the design is dead and only a resident-working-set
   design survives.
2. **Benchmark the whole pipeline end-to-end on that machine.** The planner's
   estimates have never been validated against a running model anywhere; on the
   actual target they matter more than anywhere else.
3. **Treat the GP100 findings as qualitative only.** They establish that integer
   texture paths are fast relative to their own alternatives. They do not
   establish absolute numbers for Kepler.
4. **Implement the non-matmul ops on device** (see `handoff-cost.md`) so the
   bus carries activations, not intermediate tensors. With PCIe at ~4.5 GB/s,
   one unnecessary 256 MB readback per token would cost ~57 ms — catastrophic.

## Note on the hardware record

The project's `docs/hardware-findings.md` says **GTX 670MX**; the user refers to
**GTX 675MX**. These are different GPUs (GK106 vs GK104-based). Before any
number from that doc is treated as a spec, confirm which card is actually in the
M17x R3 — it affects both the sm rating and the VRAM figure.

Files: `results/pcie-bandwidth.txt`, `results/mobile-kepler-constraints.txt`.
