# Texture-path vs precision-path measurements (GP100, 2026-11-15)

Raw evidence for the engine's core premise: when a GPU lacks fp16/int8,
drive its **texture/ROP** hardware instead of giving up.

Machine: Quadro GP100 sm_60 (Pascal), NVIDIA 555.58.02, GL 3.3.0 /
`GL_EXT_texture_integer` + `GL_ARB_shader_bit_encoding` present.
All kernels: 4096×4096 target, best of 5, weight bytes = 64 MB per run.

## Reproducing the project's own number

| kernel | GB/s |
|---|---|
| R32F fetch only (copy ceiling) | 220.1 |
| R32UI Q4, unpack 8 nibbles + MAC (project `path_opengl_q4` verbatim) | 97.3 |
| R32UI Q4, layout-corrected column addressing | 105.6 |

The project's ~100 GB/s figure reproduces on this card. Note it is **not**
the 102.4 that `neuroware bench` printed earlier — that run had a different
x-vector size; both are ~100, so the order of magnitude holds.

## The precision comparison that decides the design

Same weight bytes read (64 MB), same kernel shape, only the format changes.
"effective GB/s" is the raw texture fetch rate; the last column is that rate
divided by host RAM.

| path | bytes/weight | tex GB/s | weight GB/s | vs host RAM (29.1) |
|---|---|---|---|---|
| R32F fp32 fetch + MAC | 4.0 | 221.1 | 55.3 | 7.6× |
| R16F fp16 native fetch + MAC | 2.0 | 116.4 | 58.2 | 4.0× |
| R32UI packed fp16, bit-unpack + MAC | 2.0 | 183.0 | 91.5 | 6.3× |
| R32UI Q4 unpack + MAC | 0.5 | **98.6** | **197.2** | 3.4× |
| R8 int8 fetch + MAC | 1.0 | (see note) | — | — |
| host RAM streaming read | — | 29.1 | — | 1.0× |

**Corrected 2026-11-16 — the earlier headline here was wrong.** It read "on
Pascal, fp16 is faster than Q4 (116-183 vs 98.6 GB/s)". That compares *tex*
rates and answers the wrong question. The question that decides a format is how
fast the **weights** stream, which divides by bytes per weight:

| format | weight GB/s | vs fp32 |
|---|---|---|
| fp32 | 55.3 | 1.0× |
| fp16 native | 58.2 | 1.05× |
| fp16 packed | 91.5 | 1.65× |
| **Q4** | **197.2** | **3.57×** |

So **Q4 is ~2.1× faster than the best fp16 path and ~3.6× faster than fp32** on
this silicon — density beats fetch rate. The cross-host measurements in
`results/precision-paths.json` confirm it on three architectures: Q4 wins the
texture path everywhere (223.6 / 289.4 / 35.2 weight GB/s). Do not quote the raw
tex GB/s column as a format ranking; it is a fetch-rate column.

The "vs host RAM" column is a different question — *can the GPU read this format
faster than the CPU could read the same bytes?* — and there fp32 scores best
(7.6×) because it is the least dense. Both columns are correct; they answer
different questions, and the doc previously let one masquerade as the other.

Note: the "INT8" row above actually loaded fp32 data through an R8 sampler, so
it is not a valid int8 measurement. `tools/precision_paths.py` now measures int8
properly (real `RGBA8UI`), giving 191.9 / 230.7 / 23.6 weight GB/s.

## A bug found in the process

My first Q4 attempt returned **15.4 GB/s**. Cause: the x-vector texture was
sized `N*8` wide and addressed as `p.x*8+k`, but with a 4096-wide target that
indexes up to 32776 — past the end of a 32768-wide texture, so most fetches
missed cache and serialized. Resizing the x texture to cover the full address
range restored ~98 GB/s.

The project's own kernel (`bench.py:_GL_Q4`) has exactly this addressing shape:
`texelFetch(x, ivec2(p.x * 8 + k, 0), 0)` with `x` sized `(side*8, 1)` and the
target `side × side`. For `side = 4096` the maximum index is `4095*8+7 = 32767`,
which is *exactly* the last texel — so the project's sizing is correct at this
one dimension. It is fragile, though: any larger `side` overruns silently and
collapses the rate without erroring. Worth asserting `side*8 <= max_texture_size`.

## What the hardware supports

| capability | GP100 (Pascal, this box) | GTX 675MX (Kepler, test bed) |
|---|---|---|
| GL version | 3.3 core / 4.6 compat | **4.6.0 measured 2026-11-16** |
| `GL_EXT_texture_integer` | yes | yes (integer textures exist since GL 3.0) |
| `GL_ARB_shader_bit_encoding` | yes | yes (since 4.0) |
| `texelFetch`, `usampler2D` | yes | yes (GL 3.0+) |
| fp16 hardware | yes | **no** |
| int8 texture units | yes | **no** |
| CUDA | sm_60 (works with local build) | sm_30, below llama.cpp stock floor |
| Vulkan | 1.3.278 | 1.1.95 (< 1.2, unusable) |

**The shader the project already ships uses only GL 3.3 features**
(`#version 330`, `usampler2D`, `texelFetch`, integer shift/mask). Every one of
those is available on Kepler's OpenGL 4.3. So the Q4 texture path should run
on the GTX 675MX unchanged — which is the whole point, and it is worth verifying
there directly rather than assuming.

## The one number that matters for the GTX 675MX

From `docs/hardware-findings.md`, on Kepler:

| path | GB/s |
|---|---|
| GL texture fetch R32F | 31.7 |
| GL texture fetch R32UI packed Q4 | 16.3 |
| GL R32UI fetch + unpack 8 nibbles | 15.9 |
| DirectML fp32 GEMV | 23.9 |
| OpenCL global read float | 22.9 |
| system RAM | 13.5 |

On Kepler the texture path is the fastest compute-capable read available, and
unpacking costs nothing (16.3 → 15.9). That is the thesis confirmed on the
target silicon: **texture math beats every other option the card has**, because
the alternatives need function units Kepler does not possess.

Files: `results/precision-paths.txt`, `results/quant-kernels-fixed.txt`,
`results/q4-layout-ablation.txt`, `results/gl-floor.txt`.

---

## Third machine: TITAN X Pascal (chassis-pascal), 2026-11-16

Same kernel, same 4096×4096 target, same best-of-5, on a second Pascal part.
Machine: i7-4820K / 62 GB / 4× TITAN X (GP102) / driver 550.163.01, GL 3.3.0,
`GL_MAX_TEXTURE_SIZE` 32768. Stored in `results/texture-bench-titanx.json`.

| path | GP100 (sm_60) | TITAN X (sm_61) |
|---|---|---|
| R32F fetch (copy ceiling) | 220.1 | ~262 |
| R32UI Q4, unpack + MAC | 97.3–105.6 | ~140 |
| host RAM | 29.1 | ~25 |

The ranking holds on both Pascal parts — the fetch ceiling sits above the Q4
GEMV, and Q4 sits above host RAM — and the TITAN X is faster on both, as
expected from its higher clocks. So the design premise is not GP100-specific.

### A benchmark bug this exposed

The first `neuroware bench` invocation after the GPU had been idle reported
**18.1 GB/s** fetch and **36.5 GB/s** Q4. The next two invocations on the same
machine reported **264.6 / 132.1** and **271.6 / 136.6**. Clocks were steady
once warm (1759–1809 MHz, no throttle), and repeated in-process passes were
stable, so this is not noise: `run_bench` does one warm-up render per path,
which does not ramp the clocks, and a cold GPU under-reports the texture path
by roughly **10×** without erroring.

That matters because the whole document is a set of measured comparisons — a
benchmark that silently reads 10× low on a cold machine is worse than no
benchmark. `run_bench` should warm the device (or assert it is at boost) before
timing, or label the reading cold. Not fixed yet.

---

## Cross-host format comparison, 2026-11-16

The numbers above are all GP100. `tools/precision_paths.py` now measures the
whole format set on any GL 4.6 machine, in **both** the texture and the compute
path, at the same weight count. Stored in `results/precision-paths.json`.

The metric that decides the format is **weight GB/s** = tex GB/s ÷ bytes per
weight — how fast the weights themselves stream. Comparing raw tex GB/s to host
RAM without dividing by density gets the answer wrong.

| texture path (weight GB/s) | GP100 sm_60 | TITAN X sm_61 | GTX 670MX sm_30 |
|---|---|---|---|
| fp32 `R32F` | 65.7 | 66.7 | **7.0** |
| fp16 native `R16F` | 72.1 | 96.2 | 8.7 |
| fp16 packed `R32UI` | 118.6 | 131.6 | 11.4 |
| fp8 e4m3 packed | 181.2 | 212.4 | 12.8 |
| int8 `RGBA8UI` | 191.9 | 230.7 | 23.6 |
| **Q4 `R32UI`** | **223.6** | **289.4** | **35.2** |

| compute path (weight GB/s) | GP100 | TITAN X | GTX 670MX |
|---|---|---|---|
| fp32 | 160.2 | **158.9** | 18.5 |
| fp16 packed | 147.8 | 156.6 | 13.8 |
| fp8 e4m3 | 154.3 | 158.0 | 12.8 |
| int8 | **198.5** | 167.6 | **23.6** |
| Q4 | 145.9 | 147.6 | 12.7 |

What four hosts' worth of data says:

* **Q4 wins the texture path everywhere** — densest format, and the unpack is
  cheap enough that density beats raw fetch rate on Pascal and Kepler alike.
* **The compute path is flat across formats on Pascal** (146–199 weight GB/s):
  it is load-bound, so the unpack hardly matters. int8 edges it on the GP100,
  fp32 on the TITAN X.
* **On Kepler, fp32 through the texture path (7.0) is worse than host RAM
  (13.5)** — the path cannot pay for 4-byte weights on that card. fp16 is barely
  better. The card needs Q4 or int8.
* **No native FP8 on any of these cards** (that is Hopper/Ada). The fp8 row is an
  emulated E4M3 decode, 4 values per `u32` — the only way FP8 could be used here,
  and it lands between fp16 and int8.
* Caveat: the texture and compute rows store different byte counts (67 MB vs
  33.5 MB for Q4), so cross-path comparisons carry a cache-effects caveat. Within
  a path, every row is the same weight count and directly comparable.

The Quadro K2200 (Maxwell) row is missing — chassis-win dropped off the network
mid-run and had not come back.

---
