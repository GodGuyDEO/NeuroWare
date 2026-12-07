# Could FBO→FBO blit be an inference process chain?

Question: the GP100's `copy_framebuffer` measured **468 GB/s** (read+write),
higher than any read path. Is that a usable compute substrate for running a
model — i.e. can each pass do useful arithmetic, not just move bytes?

**Short answer: no — not as the engine.** A blit moves data; it cannot multiply.
The measurement that settles it is arithmetic intensity: a blit chain reduces
16.7 M values to 1 at **0.08 add/byte**, while a Q4 GEMV does the same useful
work at **256 MAC/byte**. Blit is 3,200× less efficient per byte moved.

But it *is* useful as a staging/reduction primitive inside a texture pipeline.
Details below, all measured on this card.

---

## 1. What a blit can and cannot do

| operation | possible? | evidence |
|---|---|---|
| copy pixels between FBOs | yes | `copy_framebuffer` 468 GB/s |
| add src+dst per pass (blend) | **no via moderngl** | `blend_func(ONE,ONE)` raises `NotImplementedError`; only `FUNC_ADD/SUBTRACT/REVERSE_SUBTRACT` exist, which apply to `SRC_ALPHA` factors, not arbitrary src+dst |
| multiply two textures | yes, in a shader | W×X elementwise **512.5 GB/s read** |
| multiply + accumulate | yes, in a shader | see §3 |
| reduce N values to 1 | yes, but wasteful | 24 passes, 0.08 add/byte |

The critical distinction: **the blit unit has no ALU.** Blending is fixed-function
(src·a + dst·b), and moderngl exposes no `ONE, ONE` factor on this build. Every
useful operation needs a fragment shader pass, which is no longer a "blit".

## 2. The reduction-chain measurement

Hierarchical halving of a 4096×4096 texture down to 1 value:

| passes | total bytes moved | rate trend |
|---|---|---|
| 1-5 | large | 764 → 190 GB/s |
| 6-12 | shrinking | 81 → 1.2 GB/s |
| 13-24 | tiny | <1 GB/s, dominated by launch overhead |

**24 passes, 192 MB moved, 16.7 M adds = 0.08 add/byte.**

The tail passes collapse because each pass renders fewer fragments than the GPU
can keep busy — overhead-bound, not bandwidth-bound. A 24-pass chain spends more
time in draw-call dispatch than in memory.

Contrast with the alternative: **one** Q4 GEMV pass reads the same 64 MB of
weight bytes exactly once and produces 16.7 M dot-product outputs, at
109.9 GB/s, i.e. **256 MAC/byte**.

```
reduction chain :  24 passes, 192 MB,   0.08 add/byte
Q4 GEMV         :   1 pass,   64 MB, 256.00 MAC/byte
```

## 3. Where the blit *does* earn its place

Three uses that are genuinely worth having:

### a. Partial-sum accumulation across passes
A texture-Q4 kernel can write partial sums to an FBO and accumulate subsequent
passes into it. This lets a single model layer be split into tiles that each
fit in cache, without materialising intermediate fp32 arrays. ROP write measured
**354.7 GB/s** and MRT writes scale with output count:

| render targets per pass | written |
|---|---|
| 1 | 286.0 GB/s |
| 2 | 339.9 GB/s |
| 4 | 372.6 GB/s |
| 8 | 439.0 GB/s |

More outputs per pass = more bandwidth, so a tiled GEMV should emit 4-8
partials per pass rather than one.

### b. Layout transformation / repacking
Q4 weights in llama.cpp's block layout are not laid out the way a texture
kernel wants. A blit-sized pass (468 GB/s read+write) is the fastest way to
repack weights into a texture-friendly layout — e.g. column-major with the
reduction dimension contiguous. This is a one-time cost per model load, not
per token, so even a modest speedup is nearly free.

### c. Multi-channel packing
RGBA32UI fetches measured **378.6 GB/s** vs R32UI **249.6 GB/s** — 1.5× from
reading four channels per texel. The blit/ROP path is how weights get packed
into that format during setup.

## 4. What this means for the engine design

| use | verdict |
|---|---|
| blit as the *compute* engine | **reject** — 0.08 add/byte, 24-pass chains, launch-overhead bound |
| shader passes as the compute engine | **adopt** — 256 MAC/byte, single pass |
| blit/ROP for weight repacking at load time | **adopt** — 468 GB/s, one-time cost |
| multi-render-target partial sums | **adopt** — 439 GB/s at 8 outputs, enables cache-resident tiling |
| hierarchical reduction as the reduction strategy | **reject** — a single wide pass beats a deep chain |

The underlying reason: a transformer layer is a **matrix-vector product**, not
a reduction tree. Its arithmetic intensity comes from reusing each weight
across many output elements within one pass. A blit chain re-reads and
re-writes the full working set once per level, which is precisely the wrong
shape for bandwidth-bound hardware.

This matches what the project already concluded in
`docs/hardware-findings.md`: ROP write 41.2 GB/s and DMA copy 44.6 GB/s were
"the fastest paths move data but do not compute". On Pascal the same
distinction holds at much higher absolute numbers.

Files: `results/blit-pipeline-feasibility.txt`,
`results/blit-blend-arithmetic.txt`, `results/blit-reduction-chain.txt`.
