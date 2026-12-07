# Hardware findings

Measured results from the project's test bed, with the method stated for each.
Numbers are properties of *this machine*, not of NeuroWare; the whole point of
the profiler is that the next machine will be different.

Test bed: **Dell M17x R3** — i7-2960XM (4c/8t, AVX, no AVX2), 32 GB DDR3, GeForce
GTX 670MX (3 GB, sm_30, driver 418.96), Vulkan 1.1.95, OpenCL 1.2, DirectML
present. Chosen deliberately for its vintage status: it is the kind of machine
the mainstream runtimes ignore.

## Tier bandwidth

Measured by `neuroware bandwidth` (2026-11-14).

| Tier | GB/s | Method |
|---|---|---|
| RAM | 13.45 | parallel streaming read, 0.5 GB, 8 threads |
| VRAM | 22.57 | DirectML batch-1 matmul, fp32, decode shape |
| disk | 1.51 | sequential read (may be page-cached) |

**The benchmark shape decides the conclusion.** A large square GEMM is
compute-bound and the GPU loses badly (27-32 vs 46-86 GFLOP/s). Decode is not a
GEMM - it is a batch-1 matrix-vector product per layer, which is pure bandwidth.
Measured that way the GPU is ~1.7x *faster* than RAM. Any statement about this
GPU's usefulness is meaningless without naming the shape.

Predicted decode speed is an **upper bound**: it assumes every weight byte is
read once per token and ignores dequantisation and compute. Measured against
llama.cpp, the bound overestimates by roughly 2x. Trust the ratio between tiers,
not the absolute number.

## The DirectML precision wall

DirectML is the only API that can drive this GPU (CUDA needs sm_75+, Vulkan needs
1.2). Batch-1 matmul bandwidth by precision:

| precision | 8 MB | 64 MB | 256 MB |
|---|---|---|---|
| fp32 | 12.3 GB/s | 22.0 | **23.9** |
| fp16 | 10.9 | 8.5 | **7.5** |
| int8 | 1.8 | 2.5 | **2.6** |

**This GPU is fp32-only in practice.** fp16 is slower per byte than fp32
(Kepler has no native half precision), and int8 is catastrophic - the
fewest-bytes option is the slowest one.

Per-node overhead is *not* a problem: 27 microseconds per DirectML node, about
10 ms for the 384 nodes a decoded token needs.

### Consequence

| path | bytes/token | effective BW | ms/token | tok/s |
|---|---|---|---|---|
| CPU, Q4 (measured) | 465 MiB | 6.2 GB/s | 75 | **15.9** |
| DirectML fp32 | 3222 MB | 23.9 GB/s | 135 | 7.4 |
| DirectML fp16 | 1611 MB | 7.5 GB/s | 215 | 4.7 |
| DirectML int8 | 806 MB | 2.6 GB/s | 310 | 3.2 |

The GPU's bandwidth advantage (~3.9x) is more than cancelled by fp32 needing
6.9x the bytes of Q4. Every DirectML path loses to the CPU.

**The blocker is kernels, not scheduling.** The speedup requires a Q4-native
kernel that dequantises in registers - the way llama.cpp's CPU kernels do.
sm_30 CUDA has no fp16 and no int8 either, so a Kepler CUDA backend hits the
identical wall. This is the hard part of the engine, and it is narrower than
"adaptive placement": the unique work is Q4-native kernels for silicon that
lacks fp16/int8.

## Every other path on this GPU

Measured the same way - each test must touch the whole buffer. DirectML is not
the only candidate; these are all the avenues a Kepler GPU exposes.

| path | direction | GB/s |
|---|---|---|
| GL texture fetch, R32F (fragment shader) | read | 31.7 |
| GL texture fetch, R8 (bytes) | read | 10.3 |
| GL texture fetch, R32UI (packed Q4) | read | 16.3 |
| DirectML batch-1 GEMV, fp32 | read | 23.9 |
| OpenCL global read, float | read | 22.9 |
| OpenCL global read, bytes | read | 5.8 |
| vertex fetch (overdraw-contaminated) | read | 1.9 |
| ROP write | write | 41.2 |
| OpenCL buffer copy (DMA engine) | read+write | 44.6 |
| system RAM | read | 13.5 |

Readings:

1. **Every compute-capable read path converges at ~23 GB/s.** OpenCL and
   DirectML agree within 4%, so that is the hardware rather than the API. There
   is no hidden faster read path.
2. **The texture path is the one exception** - 31.7 GB/s for floats, 10.3 for
   bytes. It is the fastest read that can also compute.
3. **The fastest paths move data but do not compute**: ROP write at 41 GB/s, DMA
   copy at 44.6 GB/s.
4. **Byte-oriented reads - the Q4-relevant case - are slow everywhere**, from
   5.8 to 10.3 GB/s.

What can be piggybacked: the texture fetch (fastest compute-capable read);
render-to-texture as an accumulator, since the ROP path writes at 41 GB/s and a
reduction can be done by rendering partial sums and combining them; and the DMA
engine for staging, not compute.

**The gap that remains is kernel shape, not bandwidth.** A naive texture kernel
that dequantises and accumulates in a serial loop with an integer modulo falls
to 1.7 GB/s - the bandwidth is there, the loop is wrong. Unrolled, no modulo,
enough fragments in flight: that is the same kernel problem as the DirectML case,
with a better memory path underneath.

### Packing Q4 into 32-bit texels

The 10.3 GB/s figure above was an artefact of the R8 format. Q4 packs eight values
into 32 bits, so the natural container is an R32UI texture: fetch a word, unpack
eight nibbles in the shader.

| kernel | GB/s read | G-Q4-values/s |
|---|---|---|
| R32UI, plain fetch | 16.3 | 33 |
| R32UI, fetch + unpack 8 nibbles | 15.9 | 32 |
| R32F, one fetch per fragment | 31.7 | - |

**Unpacking costs nothing** - 15.9 vs 16.3 GB/s. The earlier collapse was the
serial loop and the integer modulo, not the dequantisation.

### A layout-matched GEMV kernel

Packing is only half the problem; addressing is the other half. Measured:

| kernel | GB/s read |
|---|---|
| fetch only, trivial addressing | 30.2 |
| fetch + unpack + MAC, trivial addressing | **17.6** |
| fetch + unpack + MAC, computed address (divides + modulos) | 8.9 |

**Address arithmetic dominates.** A kernel that computes its word address with
two divides and two modulos loses two-thirds of its bandwidth. The fix is to
arrange the weight texture so fragment `(x, y)` reads texel `(x, y)` - the
layout carries the reduction structure, and the only arithmetic left is
`x*8 + k` on a cache-resident vector.

At 17.6 GB/s, OLMoE's 465 MiB/token of expert traffic takes 26.4 ms. Adding
the 298 MiB/token of non-expert weights puts the whole token at 43-51 ms,
against the CPU's measured 75 ms. **The opportunity is roughly 1.2-1.45x**,
before the cost of the reduction pass - not the 2.6x a pure copy suggests.

The gap between 30.2 and 17.6 is the arithmetic: eight unpack/multiply steps and
eight texture requests for the x vector per fragment.

### Why pre-loading the dequantised weights is worse

Materialising fp32 up front means reading the Q4 (465 MiB), writing fp32
(3222 MiB) and then reading fp32 every token (3222 MiB) - 6.9x the bytes per
token, and the fp32 copy does not fit in 3 GB at all. Dequantising in-shader is
strictly better: the Q4 bytes are read once and expanded in registers.

## Batching, measured

`llama-batched-bench` on OLMoE-1B-7B, 4 threads, ctx 512, 128 prompt / 64
generation tokens:

| sequences | PP t/s | TG t/s | aggregate t/s |
|---|---|---|---|
| 1 | 31.16 | 13.99 | 22.11 |
| 2 | 27.18 | 10.87 | 18.12 |
| 4 | 23.46 | 11.42 | 17.36 |

**Batching does not help here - aggregate throughput falls.** The CPU is
bandwidth-bound, and the KV cache (131 KB/token for this model, 16 heads with no
GQA) plus attention work grow with batch size faster than the shared weight read
saves. Prefill is faster than decode at the same settings (31 vs 14 t/s), which
is the signature of a memory-bound workload: processing 128 tokens at once
amortises the weight read, one token at a time does not.

So neither batching nor accelerator kernels move this machine much. What moves
it is reducing bytes per token, or having a faster memory path.

## Block promotion

`neuroware promote`, OLMoE-1B-7B (64 experts, 8 active, 16 layers), trace from
`llama-imatrix --output-format gguf`.

| VRAM | experts/layer | all-host | top-K | random-K | VRAM gain | picking winners |
|---|---|---|---|---|---|---|
| 4.0 | 64 | 16.50 | 22.27 | 22.27 | 1.35x | 1.00x |
| 3.0 | 52 | 16.50 | 21.91 | 20.90 | 1.33x | 1.05x |
| 2.0 | 35 | 16.50 | 20.67 | 19.22 | 1.25x | 1.08x |
| 1.0 | 17 | 16.50 | 18.84 | 17.72 | 1.14x | 1.06x |
| 0.25 | 4 | 16.50 | 17.29 | 16.77 | 1.05x | 1.03x |

**Capacity dominates selection.** Filling VRAM with experts is worth up to
1.35x; choosing *which* experts adds only 1-8% on top, and even picking the
coldest experts captures most of the benefit. Selection would matter if slots
were scarce *and* expert traffic dominated - neither holds here, because
298 MiB/token of attention and embeddings dwarf the expert traffic.

The trace is a *within-layer relative* measure: `llama-imatrix` increments
`counts[expert]` once per token slot routed to that expert, but its hooks see
only a subset of the computation, so absolute totals do not equal tokens x
slots. See the `gguf-introspection` skill.

## What this means for the engine

The tier planner, the bandwidth oracle and the promotion evaluator are all
precision-agnostic - they would drive any machine. What is gated is the payoff:
without kernels that consume the stored precision, a fast tier cannot be used,
and the planner correctly says so rather than offloading for its own sake.

## The portable benchmark

`neuroware bench` packages all of the above into one runnable report: every path
the machine has, each with its method recorded and its dependencies checked.
Missing dependencies are reported as absent with a reason, never silently
skipped, so a report from one machine can be diffed against another.

Run it on any machine to get, in one pass: host/disk bandwidth, DirectML,
OpenCL, OpenGL texture fetch, a real Q4 GEMV rate, and a verdict on whether an
accelerator path is worth planning for. That is the intended workflow - measure
first, then decide, on whatever hardware turns up.
