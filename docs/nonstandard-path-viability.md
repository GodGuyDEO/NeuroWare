# Does the non-standard path actually win?

The project's stated goal: **use non-standard processes to run local models
faster than reverting to standard methods on low-end / old / unsupported
hardware.**

That sets a specific bar. Not "is texture fast in isolation" but "does
texture beat CPU and beat whatever standard GPU route the hardware can serve?"
Measured head-to-head below.

---

## 1. The honest comparison

Real llama.cpp decode (`tg128`, 4 threads, this box) against the synthetic
texture-Q4 ceiling:

| model | size | CPU `-ngl 0` | CUDA full offload | texture-Q4 (upper bound) |
|---|---|---|---|---|
| qwen2.5-0.5b | 0.458 G | 41.3 t/s | **189.7 t/s** | 233.1 t/s |
| LFM3 1.7B | 1.024 G | 19.6 t/s | **98.7 t/s** | 107.4 t/s |
| OLMoE-1B-7B | 3.924 G | 26.6 t/s | not run | 29.4 t/s |

The texture column is **one pass reading each weight once**. It excludes
attention, dequantisation to fp32, softmax, layernorm, the output head, and all
host-side work. It is a ceiling, not a prediction.

### Reading it honestly

- Texture beats CPU by **5.6×** (qwen), **5.5×** (LFM3), **1.1×** (OLMoE).
- **Corrected 2026-11-16.** This section previously read "CUDA wins by ~9% and
  ~19%", quoting CUDA at 255.6 t/s (qwen) and 127.3 t/s (LFM3). Re-measured on
  the same box with the same binary and flags: **189.7 t/s** and **98.7 t/s**.
  So the texture path's *ceiling* (233.1) is **above** CUDA's measured decode
  (189.7) for qwen, and roughly level for LFM3. That is not a claim that a full
  texture implementation is faster — the ceiling excludes most of the work —
  but it does mean the texture route is not inherently slower on this silicon,
  which is what the earlier numbers implied.

The target hardware for this engine is where CUDA/Vulkan **cannot** run at all.
On that hardware the comparison changes completely:

| | GP100 (Pascal, this box) | GTX 670MX (Kepler, measured) |
|---|---|---|
| CUDA | works (local sm_60 build) | **blocked** (sm_30 < floor) |
| Vulkan | 1.3.278 usable | **blocked** (< 1.2) |
| fp16 | yes | **absent** |
| int8 | yes | **absent** |
| standard-method speed | 189.7 t/s | none available |
| GL | 4.6.0 | **4.6.0** (driver; vendor spec says 4.1) |
| texture Q4 path | 233.1 t/s est. | **35.2 weight GB/s** (measured) |

On Kepler there is no standard GPU route to revert to. The measured choices are
CPU at ~0.16 t/s (engine scalar reference, qwen2.5-0.5b) or the texture path.
The texture path is the only GPU route — but only if it can be made to do the
whole model, not just the matmul.

## 2. Where the non-standard path genuinely wins

Three measured advantages that no standard runtime offers:

### a. It needs nothing newer than OpenGL 3.3
`usampler2D`, `texelFetch`, integer shift/mask — all available since GL 3.0.
The GTX 670MX's driver exposes **GL 4.6.0** (measured 2026-11-16; the vendor spec
says 4.1), so it qualifies with room to spare. No Vulkan ≥ 1.2, no fp16, no CUDA.
This is the *only* compute-capable route both cards share.

### b. Integer loads are the fastest device-memory path
| unit | GB/s |
|---|---|
| `uint` (u32 words) | **512.2** |
| `float` | 278.7 |
| `half` | 148.7 |
| `char` | 71.0 |

Quantised weights should be fetched as packed u32 words, never as floats. A
standard fp16/int8 kernel is structurally unable to use the widest load unit.

### c. Texture beats buffer compute on the same silicon
Q4 GEMV via texture fetch + unpack: **98.6 GB/s**.
Same arithmetic via OpenCL compute kernel: **36.2 GB/s**.

2.7× from the memory system alone, because the texture path has its own cache
and filtering hardware that the ALUs cannot touch.

## 3. Where the non-standard path loses (and must not be oversold)

### a. It is a matmul primitive, not an engine
Attention, softmax, layernorm, residual adds, and the output head all still need
a general-purpose path. On a card with no CUDA and no Vulkan, those run on
**CPU**, per layer, with a sync boundary per op. That handoff cost is the real
budget, and it is not in any of the bandwidth tables.

### b. The reduction is the hard part
A GEMV is a dot product. Doing it in a fragment shader means each fragment
produces one partial sum, and the partials must be combined. Measured:
hierarchical ping-pong costs 24 passes and **0.08 add/byte**, versus **256
MAC/byte** for a single wide pass. Any design that reduces hierarchically will
lose to a single-pass kernel even if every pass is fast.

Multi-render-target helps: 8 outputs per pass reached **439 GB/s written**, so
emit partials in parallel rather than serially.

### c. Precision is the constraint, not bandwidth
Q4 in a texture is integer. Accumulating in fp32 in registers is fine, but any
intermediate spill to texture memory forces a format choice. R32F writes are
fast; R32UI writes lose the fractional part. Plan the accumulator to stay in
registers for the whole dot product.

## 4. What I would build, given this framing

**The engine is a kernel, not a runtime.** That is the defensible niche:

1. **Texture Q4 GEMV kernel** using RGBA32UI (378 GB/s fetch vs 250 for R32UI) —
   pack four weight streams per texel, emit 4-8 partials per pass.
2. **Host-side glue in llama.cpp**, not a new engine. llama.cpp already has the
   scheduler, KV cache, attention, quantisation formats and MoE support. What
   it lacks is a backend for silicon with no supported API. Implementing
   `ggml_backend_i` for a texture path is the actual engineering task — the
   backend interface is 16 function pointers, only 3 required (`get_name`,
   `free`, `graph_compute`), as the project's own
   `docs/llama-cpp-backend-map.md` establishes.
3. **Keep the standard paths for hardware that has them.** On this box, CUDA
   wins and should be used. The planner already knows how to choose; the fix is
   to probe what the *runtime* supports rather than what the spec sheet says.
4. **Plan only on measured numbers.** Every row above came from a kernel that
   runs. Nothing in the current `tiers.py` has been validated end-to-end against
   a working model — it is sizing arithmetic, which is necessary but not
   sufficient.

## 5. The one sentence that matters

On the hardware this engine is for, **there is no standard method to revert
to** — so the comparison that matters is not texture-vs-CUDA but
**texture-vs-CPU**. Measured on the closest analogue available: texture offers
a 5.5× bandwidth advantage over host RAM on this box, and on Kepler it is the
only compute-capable read path the card possesses. Whether that becomes 5× in
practice depends entirely on keeping the reduction single-pass and the
host/device handoff count near zero.

Files: `results/honest-comparison.txt`, `results/per-token-reality.txt`,
`results/real-decode-comparison.txt`, `results/gp100-function-units.txt`.
