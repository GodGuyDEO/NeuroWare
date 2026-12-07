# Shader calculations: which shader route, measured

Measured 2026-11-15 on the GP100 box. Raw output: `results/shader-paths.txt`.

## The question

"Shader calculations" is the engine's compute path — the whole point of the
project is to drive a GPU through whichever function unit it has. The open
question is *which shader route*, and whether a compute shader beats the
fragment/texture path that `bench.py` already prototypes.

## Head-to-head

Same traffic on every path: **268 MB of Q4 weights read per pass**, working set
far above the 4 MB L2, best of 5, each kernel unpacking 8 nibbles per `u32` and
multiplying, each writing a result back so the compiler cannot elide the loads.

| path | read | write | time | GB/s read |
|---|---|---|---|---|
| fragment `R32UI` (texture) | 268 MB | 268 MB | 2.3 ms | 115.0 |
| fragment `RGBA32UI` (texture, 4 streams) | 268 MB | 67 MB | 2.1 ms | **128.4** |
| GL compute shader (SSBO) | 268 MB | 262 KB | 2.1 ms | **127.2** |
| OpenCL `uint` SSBO | 268 MB | 262 KB | 4.2 ms | 64.0 |

GL 4.6.0 context (`moderngl.create_standalone_context(require=460)`); the
default standalone context is only GL 3.3 and cannot run compute shaders.

Correctness: the compute kernel was checked against a NumPy reference
(64 rows x 8192 cols, max abs error 2.4e-3 — fp32 accumulation ordering). A
number from a kernel that does not multiply is not a number.

## What it means

**Corrected 2026-11-16 — the original headline here ("a compute shader is not
faster than the texture path; they tie at ~128 GB/s") was true only for the
uncoalesced kernel, and it was left standing above its own correction.**

With the operand coalesced, the same comparison reads:

| path | GP100 | TITAN X | K2200 | GTX 670MX |
|---|---|---|---|---|
| texture `RGBA32UI` | 128.4 | 179.6 | 21.0 | 21.8 |
| compute, original operand | 139.1 | 157.7 | 3.3 | 2.8 |
| compute, coalesced operand | **164.2** | **164.6** | 23.6 | 14.6 |

So the honest summary is **architecture-dependent, not a tie**:

* **Pascal** — a coalesced compute shader is the fastest of the three (164 vs
  128 texture). The original "they tie" was an artefact of the uncoalesced
  operand.
* **Pre-Pascal (Kepler, Maxwell)** — the texture path wins. Even coalesced,
  compute loses on Kepler (14.6 vs 21.8) and only ties on Maxwell (23.6 vs
  21.0). Uncoalesced, it loses by ~7×.

**The compute shader's advantage is coverage, not speed.** The texture path
needs only GL 3.3; compute needs GL 4.3 (or Vulkan 1.0+ / OpenCL). That is the
real reason to keep both.

**OpenCL is 2x behind both.** 64.0 GB/s here, with the same coalesced shape. An
earlier measurement put it at 36.2 GB/s with a different kernel shape — kernel
shape matters more than the API.

## The lesson that transfers: coalescing

The first compute kernel assigned one row per invocation:

```glsl
uint row = gl_GlobalInvocationID.x;      // 32 lanes -> 32 rows
... w[row * words + i]                   // lanes 4 KB apart
```

That measured **3.3 GB/s** — 38x slower than the same shader with lanes spread
across columns of one row and a shared-memory tree reduction:

```glsl
uint row = gl_WorkGroupID.x;
uint lane = gl_LocalInvocationID.x;
for (uint i = lane; i < words; i += 256u) { ... }   // consecutive lanes -> consecutive words
```

Any backend port — Vulkan, OpenCL, Metal — has the same trap. Coalescing first,
then micro-optimisation.

## Comparability caveats

* The earlier texture numbers (98.6, 97.3, 105.6 GB/s) were taken on **64 MB**
  working sets; at 268 MB the same kernel reads 115.0 GB/s. Do not compare
  numbers across working sets — the doc's rule that planning numbers must come
  from working sets larger than L2 applies to cross-run comparison too.
* `RGBA32UI` gave 128.4 vs `R32UI` 115.0 — a 1.12x gain here, not the 1.5x the
  fetch-only numbers suggest. The 4-channel win shrinks once the kernel is
  compute-limited rather than fetch-limited.
* The fragment path's 268 MB of writes are real work it is doing in the same
  time; the comparison is fair on reads and generous to the fragment path.

## Reproduce

```bash
python3 tools/shader_paths.py
python3 tools/verify_compute.py
```

(`moderngl` and `pyopencl` are optional dev dependencies, not package
dependencies — `neuroware` itself is stdlib only.)

---

## Second machine: TITAN X Pascal (chassis-pascal), 2026-11-16

Same script, same 268 MB working set, GL 4.6.0 context. Machine: i7-4820K /
62 GB / 4× TITAN X (GP102) / driver 550.163.01. Stored in
`results/shader-paths-titanx.json`.

| path | GP100 (sm_60) | TITAN X (sm_61) |
|---|---|---|
| fragment `R32UI` (texture) | 115.0 | **159.6** |
| fragment `RGBA32UI` (texture, 4 streams) | 128.4 | **179.6** |
| GL compute shader (SSBO) | 127.2 | **157.6** |
| OpenCL `uint` SSBO | 64.0 | n/a — no OpenCL platform |

Correctness re-checked on this card: `tools/verify_compute.py` reports
**MATCH**, max abs error 0.0043 over 64×8192.

The shape is the same as on GP100: the 4-stream texture path and the compute
shader sit together at the top, both ahead of single-stream `R32UI`, and the
compute shader still writes 262 KB against the fragment path's 268 MB without
pulling clear — the reads dominate at this working set on both Pascal parts.
TITAN X is faster on every path, as its higher clocks would suggest.

### The cold-start effect hits this script too

The first invocation after the GPU had been idle reported **5.9 / 60.9 / 22.9
GB/s**; the next two reported **130.1 / 155.7 / 155.8** and **159.6 / 179.6 /
157.6**. Same ~10× penalty, same cause, as `results/texture-bench-titanx.json`
records for `neuroware bench`. Both scripts need a warm-up before they are
trustworthy, and neither has one.

---

## Fourth machine: Quadro K2200 (chassis-win, Maxwell), 2026-11-16

`chassis-win@192.0.2.30` — Windows 10 Pro 19045, Xeon E5640, 144 GB,
**Quadro K2200** (Maxwell GM107, sm_50, 4 GB, driver 582.78, OpenGL 4.6.0, 364
extensions). Stored in `results/shader-paths-k2200.json`.

| path | GP100 | TITAN X | **K2200** | GTX 670MX |
|---|---|---|---|---|
| fragment `R32UI` (texture) | 115.0 | 159.6 | **19.0** | 19.9 |
| fragment `RGBA32UI` (texture, 4 streams) | 128.4 | 179.6 | **21.0** | 21.8 |
| GL compute, original `x` | 139.1 | 157.7 | **3.3** | 2.8 |
| GL compute, coalesced `x` | 164.2 | 164.6 | **23.6** | 14.6 |

Correctness: **MATCH**, max abs error 0.0022.

**Maxwell behaves like Kepler, not Pascal.** The uncoalesced `x` read costs
**7.1×** here (3.3 → 23.6 GB/s) — slightly worse than Kepler's 5.2× and far
worse than Pascal's 1.04–1.18×. With the fix, compute (23.6) is level with the
4-stream texture path (21.0).

Note the texture rates: K2200 19.0/21.0 and GTX 670MX 19.9/21.8 are nearly
identical, a decade and two generations apart. Both are compute-bound in this
kernel, not bandwidth-bound.

## The four-host picture

| path (268 MB) | GP100 sm_60 | TITAN X sm_61 | K2200 sm_50 | GTX 670MX sm_30 |
|---|---|---|---|---|
| texture `R32UI` | 115.0 | 159.6 | 19.0 | 19.9 |
| texture `RGBA32UI` | 128.4 | 179.6 | 21.0 | 21.8 |
| compute, original `x` | 139.1 | 157.7 | 3.3 | 2.8 |
| compute, coalesced `x` | 164.2 | 164.6 | 23.6 | 14.6 |
| coalescing gain | 1.18× | 1.04× | **7.1×** | **5.2×** |

Two conclusions the four hosts make clear:

1. **The pre-Pascal penalty is memory-access efficiency, not compute-shader
   support.** Kepler and Maxwell both have compute shaders and both lose ~7× to
   an uncoalesced read; Pascal loses ~1.05×. The engine's `x` layout must be
   coalesced — it is the single largest lever on the target class.
2. **Even fixed, the compute path does not beat texture on Kepler** (14.6 vs
   21.8) and only ties it on Maxwell (23.6 vs 21.0). So for a pre-Pascal target
   the texture path is the safer default, exactly as the project originally
   assumed.

## Third machine: GTX 670MX (M17X R3), 2026-11-16

The project's stated primary target, measured directly rather than from a spec
sheet. `GodGuy@192.0.2.40` — Windows 10 Pro 19045, i7-2960XM, 32 GB,
**GeForce GTX 670MX** (Kepler GK106, sm_30, 3 GB, driver 418.96). Stored in
`results/shader-paths-gtx670mx.json`.

### The floor question, answered

`tools/glprobe-win.ps1` reports:

```
GL_VERSION   : 4.6.0 NVIDIA 418.96
GL_RENDERER  : GeForce GTX 670MX/PCIe/SSE2
ARB_compute_shader               : True
ARB_shader_storage_buffer_object : True
EXT_texture_integer              : True
extension_count                  : 344
```

The vendor spec says OpenGL 4.1; the driver exposes **4.6 with compute shaders**.
So `docs/target-gtx675mx.md`'s conclusion that "every path must be GL 3.x /
integer-texture based" was wrong — but the section below shows the compute path
is not the one to use anyway.

### Head-to-head

| path | GP100 (sm_60) | TITAN X (sm_61) | **GTX 670MX (sm_30)** |
|---|---|---|---|
| fragment `R32UI` (texture) | 115.0 | 159.6 | **19.9** |
| fragment `RGBA32UI` (texture, 4 streams) | 128.4 | 179.6 | **21.8** |
| GL compute shader (SSBO) | 127.2 | 157.6 | **2.9** |
| OpenCL `uint` SSBO | 64.0 | n/a | n/a |

Correctness holds: `tools/verify_compute.py` → **MATCH**, max abs error 0.0023
(64×8192). Three consecutive runs reproduced 19.8–19.9 / 21.8–21.9 / 2.9.

**On Kepler the texture path beats the GL compute shader by ~7×** — the exact
opposite of Pascal, where they tie. This is the project's original thesis
vindicated on the target silicon: the texture/ROP route is the one that matters
when the card lacks the function units.

### Why the compute path is slow here — and the fix

`tools/diag_compute_paths.py` runs the same loads and arithmetic in six shapes:

| variant | GTX 670MX | GP100 |
|---|---|---|
| A loads + MAC + tree reduce | 2.8 | 139.1 |
| B loads + MAC, no reduce | 2.8 | 137.7 |
| C pure SSBO read, no MAC | 46.3 | 402.5 |
| D integer unpack, no float | 34.8 | 378.9 |
| D2 float MAC, `x` = constant | 35.2 | 356.7 |
| **F float MAC, `x` transposed (coalesced)** | **14.6** | **164.2** |

The reduction costs nothing (A = B), the loads are fine (C), the integer unpack
is fine (D), and the ALU is fine — a register-only kernel measured **490 GFLOP/s**
against a ~1.15 TFLOP/s nominal peak. The cost is the **`x` access pattern**:
`x[i*8+k]` makes each warp instruction touch 32 addresses 32 bytes apart.

Transposing `x` to `xt[k*words + i]` makes the identical read coalesced and gives
**5.2× on Kepler** (2.8 → 14.6 GB/s) — and it is *also* a win on Pascal
(137.7 → 164.2). The transposed layout should be the default in the engine's Q4
GEMV kernel.

Even fixed, the compute shader does not overtake the texture path on Kepler
(14.6 vs 19.9 GB/s), so the conclusion stands: **on this target, drive the
texture path.**

### Not covered

* **The engine (`core/`) was not built here** — no MSVC, no mingw. The GL probe
  and the benchmark tooling are separate from `core/`.
* The texture-path *rate* figure of 15.9 GB/s in `docs/hardware-findings.md` is
  now superseded by the measured 19.9 GB/s above (different kernel shape).
