# llama.cpp internals — seam map for NeuroWare

Reverse-engineering notes against **llama.cpp b12383, commit `c56be86`** — the exact
source for the prebuilt binary we run (`system_fingerprint: b12383-c56be864f`).

Reference checkout: `.references/llama.cpp` (read-only, gitignored).
Companion document: [`llama-cpp-backend-map.md`](llama-cpp-backend-map.md) — the full
backend-interface reference (every function pointer, registration API, minimal backend
checklist). This file is the synthesis across all four seams.

## Method

Two sources, used together:

1. **Empirical** — `llama-cli --verbose` on a real model (Qwen2.5-0.5B Q4_K_M, 24 GGUF
   layers). The load log exposes the seams as they actually execute:
   `load_tensors: layer N assigned to device ...`, `offloaded 0/25 layers`,
   `sched_reserve: ... compute buffer size`, `common_fit_params: ...`.
2. **Static** — reading the source at the matching commit, with `file:line` for every
   claim below.

Nothing here is inferred from documentation or from other versions.

---

## Seam 1 — Backend interface

Full detail in `llama-cpp-backend-map.md`. The load-bearing facts:

- `struct ggml_backend` is `{ ggml_guid_t guid; struct ggml_backend_i iface;
  ggml_backend_dev_t device; void * context; }` (`ggml/src/ggml-backend-impl.h:167-172`).
- `struct ggml_backend_i` (`:130-165`) has 16 function pointers. Only **three are
  required**: `get_name`, `free`, `graph_compute`. Everything else is optional with a
  documented fallback (`ggml-backend.cpp:366-969`).
- Op routing is **device-level**: `ggml_backend_supports_op` → `ggml_backend_dev_supports_op`
  (`ggml-backend.cpp:810-813`), plus `supports_buft` and `offload_op`.
  `ggml_backend_tensor_op` does not exist in this tree.
- Registration: `ggml_backend_register` (`ggml/include/ggml-backend.h:248`, impl
  `ggml-backend-reg.cpp:298-300`) into a process-global singleton (`:292-295`).
  A dynamic backend exports `ggml_backend_<name>_reg` + `GGML_BACKEND_DL_IMPL`
  (`ggml-cpu/ggml-cpu.cpp:707-720`).
- The reg's `api_version` must equal `GGML_BACKEND_API_VERSION`, which is **3** in this
  tree (`ggml-backend-impl.h:11`); it is checked on load (`ggml-backend-reg.cpp:246-257`),
  and `ggml_backend_score() == 0` rejects the library before `ggml_backend_init`
  (`:229-235`).
- Scheduler hard constraints on any new backend: the **last** scheduler backend must be
  `GGML_BACKEND_DEVICE_TYPE_CPU` (`ggml-backend.cpp:2311`), and the buffer type returned
  by `get_buffer_type` must satisfy that backend's own `supports_buft` (`:2358`).
- The CPU backend is the template and **claims every op it does not explicitly reject**
  (`ggml-cpu.cpp:485-486`) — so any op a new backend declines falls through to CPU.

**Implication:** a NeuroWare backend for legacy silicon is a *narrow* deliverable —
three required function pointers plus a device and a buffer type. It is not a fork of
the runtime.

---

## Seam 2 — Tensor → device assignment (the offload seam)

This is the "pool in RAM, GPU as accelerator" decision point.

### Where the parameters are parsed

| Flag | Parsed at | Effect |
|---|---|---|
| `-ngl`, `--gpu-layers` | `common/arg.cpp:2779-2789` | `-1` = auto, `<= -2` = all, else exact; stored in `common_params::n_gpu_layers` (`common/common.h:501`) |
| `-ot`, `--override-tensor` | `common/arg.cpp:229`, `:2727` | `parse_tensor_buffer_overrides` → `params.tensor_buft_overrides` |
| `-cmoe`, `--cpu-moe` | `common/arg.cpp:2734` | pushes `llm_ffn_exps_cpu_override()` onto `tensor_buft_overrides` |
| `-ncmoe`, `--n-cpu-moe N` | `common/arg.cpp:2744` | `llm_add_n_cpu_ffn_overrides(...)` |

Overrides are `{ const char * pattern; ggml_backend_buffer_type_t buft; }`
(`include/llama.h:325-328`) and are handed to the model params at
`common/common.cpp:1710-1714`, then applied in the loader by
`select_weight_buft(...)` (`src/llama-model-loader.cpp:1162`).

So `--cpu-moe` is not a layer count — it is a **tensor-name pattern that redirects MoE
expert weights to a CPU buffer type**.

### The assignment loop

`llama_model::load_tensors` (`src/llama-model.cpp`), key lines:

```cpp
1694  const int n_layer_all = hparams.n_layer_all;
1695  const int n_gpu_layers = this->n_gpu_layers();
...
1778  const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
1779  const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);
1780  auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {
1781      const bool is_swa = il < n_layer_all && hparams.is_swa(il);
1782      if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
1783          LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", ...);
1784          return {cpu_dev, &pimpl->cpu_buft_list};
1785      }
1786      const int layer_gpu = std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(il - i_gpu_start)/act_gpu_layers) - splits.begin();
1788      LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", ...);
1789      return {dev, &pimpl->gpu_buft_list.at(dev)};
1790  };
...
1797  pimpl->dev_layer.resize(n_layer_all);
1798  for (int il = 0; il < n_layer_all; ++il) {
1799      pimpl->dev_layer[il] = get_layer_buft_list(il);
1800  }
1802  // assign the output layer
1803  pimpl->dev_output = get_layer_buft_list(n_layer_all);
```

### Why the log says 25 layers for a 24-layer model

`get_layer_buft_list` is called for `il = 0 .. n_layer_all` **inclusive** — the final
call at `:1803` is the non-repeating output layer, using index `n_layer_all`. The
offload arithmetic therefore uses `n_layer_all + 1` (`:1778-1779`), which is why
`llama-cli` reports `offloaded 0/25 layers` for a model whose GGUF `block_count` is 24.

`is_swa` is `il < n_layer_all && hparams.is_swa(il)` (`:1781`) — a per-layer
sliding-window-attention flag, not a device property.

**Calibration for the dispatcher:** NeuroWare's `layers` should be read as
`block_count + 1` when comparing against llama.cpp's own offload counts. Our current
planner reports `block_count`; the difference is one layer of conservatism (safe
direction), but the doc should state it.

### The automatic fit — already exists, and it is on by default

`common_params::fit_params` defaults to **true** (`common/common.h:504`), with
`fit_params_min_ctx = 4096` (`:506`) and a per-device target of 1 GiB
(`fit_params_target`, `:509`). Entry points:

- `common_fit_apply` (`common/common.cpp:1238`) — no-op when `fit_params` is false,
  otherwise calls `common_fit_params`.
- `common_fit_params` (`common/fit.cpp:980`) → `common_params_fit_impl` (`:264`).
- Flags: `--fit`, `--fit-print`, `--fit-target`, `--fit-min-ctx`
  (`common/arg.cpp:2861-2916`).

What it does:

- If the user already set `n_gpu_layers`, it **aborts**:
  `throw common_params_fit_exception("n_gpu_layers already set by user ...")`
  (`fit.cpp:550-551`).
- It estimates per-layer weight bytes and computes how many layers fit
  (`fit.cpp:496`: `model_per_layer = sum_projected_model / min(n_gpu_layers, hp_ngl)`).
- It can **reduce the context** to make the model fit, by linear interpolation between
  a minimum and maximum context size (`fit.cpp:480-548`), and throws if that fails.
- It can assign **fractions of layers**: `fit.cpp:634-686` writes both
  `mparams.n_gpu_layers` and `mparams.tensor_buft_overrides`, using
  `get_overflow_pattern(...)` and `LAYER_FRACTION_MOE` to push the overflow tensors of
  a partially-offloaded layer to the CPU (`:677-678`).

**This is the single most important finding for NeuroWare.** llama.cpp already:

- decides `n_gpu_layers` from free device memory (on by default),
- can split a single layer across devices via tensor buffer overrides,
- and disables all of it the moment you pass `-ngl`.

So "plan the layer split for constrained hardware" is a problem llama.cpp has already
attacked. NeuroWare's planner must be positioned against *what the fit does not do*:
it is a one-shot, free-memory-driven, weight-size estimate. It is not activation-aware,
not neuron-aware, not latency-aware, and it does not consider the KV cache growth over
time or the CPU-side cost of the layers it leaves behind.

---

## Seam 3 — Scheduler, allocator, graph

### Scheduler

`struct ggml_backend_sched` (`ggml/src/ggml-backend.cpp:1186-1258`):

- `backends[]` / `bufts[]` / `galloc` (`:1192-1194`)
- per-tensor backend assignment: `hv_tensor_backend_ids` (`:1198`), plus
  `hv_tensor_copies` / `hv_tensor_requires_copy` (`:1199-1200`)
- `node_backend_ids` / `leaf_backend_ids` and their previous-graph copies
  (`:1202-1206`) — the scheduler re-plans only when assignments change
- `splits` (`:1212`) of type `ggml_backend_sched_split` (`:1175-1184`:
  `backend_id`, `i_start`, `i_end`, `inputs`, and a graph view)
- pipeline-parallel copies and events (`:1216-1223`)
- three callbacks: `callback_eval`, `callback_copy`, `callback_realloc`
  (`:1227-1234`)

API:

| Function | Line | Notes |
|---|---|---|
| `ggml_backend_sched_new(backends, bufts, n_backends, graph_size, parallel, op_offload)` | `:2302` | asserts the **last backend is CPU** (`:2311`); `n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1` (`:2326`); `galloc = ggml_gallocr_new_n(bufts, n_backends)` (`:2367`) |
| `ggml_backend_sched_split_graph` | `:1483` | the split algorithm |
| `ggml_backend_sched_reserve` | `:2433` | split + `ggml_gallocr_reserve_n` |
| `ggml_backend_sched_reserve_size` | `:2419` | measure-only (`no_alloc`) path used to size buffers |
| `ggml_backend_sched_alloc_graph` | `:2450` | split + `ggml_backend_sched_alloc_splits` |
| `ggml_backend_sched_graph_compute_async` | `:2475` | allocates if needed, then `ggml_backend_sched_compute_splits` |
| `ggml_backend_sched_set_tensor_backend` | `:2558` (decl `ggml-backend.h:370`) | the hook that pins a tensor to a backend |

### Allocator

`ggml_gallocr` (`ggml/src/ggml-alloc.c`) is a two-pass allocator:

- `ggml_gallocr_reserve_n_size` (`:948`) — `no_alloc = true`, computes the buffer
  sizes per `galloc` buffer.
- `ggml_gallocr_reserve_n` (`:959`) / `ggml_gallocr_reserve` (`:963`) — real
  allocation, via `ggml_gallocr_reserve_n_impl` (`:822`).
- `ggml_gallocr_get_buffer_size` (`:1097`) — what `ggml_backend_sched_reserve_size`
  returns per backend (`ggml-backend.cpp:2555`).

### llama.cpp glue

- `llama_context::sched_new` (`src/llama-context.cpp:771-786`) — builds the scheduler
  from `backend_ptrs` / `backend_buft`, then registers two callbacks:
  ```cpp
  782  ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
  783  ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
  ```
- `llama_context::sched_reserve` (`:788+`) — reserves the worst-case graph;
  `n_tokens = min(n_ctx, n_ubatch)` (`:802`), `max_nodes = graph_max_nodes()` (`:804`).
- `llama_context::graph_compute` (`:3123-3152`) — sets the CPU threadpool, then
  `ggml_backend_sched_graph_compute_async` (`:3144`).
- `llama_context::sched_copy_experts` (`:3154`) — the copy callback; interacts with
  `moe_cache` (`:3158`).
- `llama_context::sched_graph_realloc` (`:3104`) — traces unexpected reallocations.

**Extension points for a custom policy** (all three are already used by llama.cpp
itself):

1. `ggml_backend_sched_set_tensor_backend` — called from `src/llama-graph.cpp:3144`,
   `src/llama-context.cpp:3256`, `src/llama-moe-cache.cpp:933`.
2. `ggml_backend_sched_set_copy_callback` / `set_realloc_callback` — where MoE expert
   copies and graph growth are handled.
3. Replacing `ggml_backend_sched_split_graph` / supplying a custom `galloc` — the
   deepest option, and the one that would be needed for neuron-level offload.

---

## Seam 4 — CUDA backend and compute-capability guards

### The guard vocabulary starts at Pascal

`ggml/src/ggml-cuda/common.cuh:49-62`:

```c
#define GGML_CUDA_CC_PASCAL          600
#define GGML_CUDA_CC_DP4A            610
#define GGML_CUDA_CC_VOLTA           700
#define GGML_CUDA_CC_TURING          750
#define GGML_CUDA_CC_AMPERE          800
#define GGML_CUDA_CC_AMPERE_GA10X    860
#define GGML_CUDA_CC_ORIN            870
#define GGML_CUDA_CC_ADA_LOVELACE    890
#define GGML_CUDA_CC_HOPPER          900
#define GGML_CUDA_CC_BLACKWELL       1200
#define GGML_CUDA_CC_DGX_SPARK       1210
#define GGML_CUDA_CC_RUBIN           1300
```

**There is no Kepler macro** (no 300/350/370). Every `__CUDA_ARCH__ >= GGML_CUDA_CC_*`
guard therefore treats a Kepler part as "below all thresholds". This is the root cause
of the sm_30 incompatibility, and it is why a port must *add* a define rather than
adjust a threshold.

### The build's architecture list also starts above Kepler

`ggml/src/ggml-cuda/CMakeLists.txt:21-71`:

- `50-virtual 61-virtual 70-virtual` when CUDA < 13 (`:44-46`)
- `75-virtual 80-virtual 86-real` (`:48`)
- `89-real 90-virtual` when CUDA >= 11.8 (`:50-52`)
- `120a-real` when CUDA >= 12.8 (`:54-66`); `103-real 121a-real` when >= 12.9 (`:67-69`)

The comments at `:23-33` state the feature each threshold gates (FP16 intrinsics at 60,
`__dp4a` at 61, FP16 tensor cores at 70, int8 tensor cores at 75, ...).

### Op dispatch

`ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst)`
— `ggml/src/ggml-cuda/ggml-cuda.cu:2708`, invoked from the backend's `graph_compute`
path at `:5361`.

### cuBLAS usage (the sm_30 compile/link risk)

`ggml-cuda.cu:1962-2024` selects one of four GEMM paths:

| Path | Line | Note |
|---|---|---|
| `cublasSgemm` | `:1967` | F32, single matrix |
| `cublasGemmEx` | `:1974` | non-F32, single matrix |
| `cublasGemmStridedBatchedEx` | `:1989` | no broadcast, contiguous |
| `cublasGemmBatchedEx` | `:1998` | fallback, needs a pointer-array kernel |

The source comment at `:1962-1964` is explicit:

> "Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
> However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower..."

`cublasGemmStridedBatchedEx` is the call the community Kepler patch replaces. The
linking is `CUDA::cudart_static CUDA::cublas CUDA::cublasLt` (`CMakeLists.txt:167`).

### Other arch-sensitive code seen

- `allreduce.cu:168`, `:412` — gated on `GGML_CUDA_CC_VOLTA`.
- `argmax.cu:25` — `__shfl_xor_sync(...)`, i.e. the warp-synchronous intrinsics that
  Kepler (sm_30) lacks in their `_sync` form.
- C++ standard: `ggml/CMakeLists.txt:293` sets `CMAKE_CXX_STANDARD 17`; the Kepler
  patch forces C++14 for the CUDA compilation.

### What a Kepler sm_30 port must change (code-derived)

1. Add a `GGML_CUDA_CC_KPLER`-style define and the corresponding
   `#if __CUDA_ARCH__ >= ...` handling in `common.cuh`.
2. Add `30` to `CMAKE_CUDA_ARCHITECTURES` in `ggml-cuda/CMakeLists.txt` (CUDA 10.1
   still accepts `compute_30`; verified — the installed `nvcc` V10.1.105 arch list
   contains `sm_30`/`compute_30`).
3. Warp-intrinsic shims: `__shfl_sync`/`__shfl_xor_sync` → `__shfl`/`__shfl_xor`
   (Kepler has no `_sync` variants).
4. Replace `cublasGemmStridedBatchedEx` with an sm_30-safe path.
5. Force C++14 for the CUDA translation units (nvcc 10.1 has no working C++17).
6. Disable FlashAttention, BF16 and CUDA Graphs (no FP16 compute / tensor cores).
7. Expect to adapt the community patch (written for GCC/Linux) to MSVC.

---

## Empirical check: `--fit` on a CPU-only build

Same model, same ctx (512), same 1 token — the only difference is `-ngl`:

| | A: no `-ngl` (fit active) | B: `-ngl 0` |
|---|---|---|
| fit | `common_fit_a: fitting params to device memory ...` | same entry point |
| per-layer assignment | `layer 0..24 assigned to device CPU` | `layer 0..24 assigned to device CPU` |
| summary | `offloaded 25/25 layers to GPU` | `offloaded 0/25 layers to GPU` |
| fit projection | `projected to use 506 MiB of host memory vs. 32749 MiB of total host memory`; `will leave 32243 >= 1024 MiB of system memory, no changes needed` | — |

**The summary line is not truth.** Both runs place every layer on the CPU; run A
nevertheless reports 25/25 layers offloaded. Two code paths produce this:

- `llama_model::n_gpu_layers()` returns `hparams.n_layer_all + 1` whenever
  `params.n_gpu_layers < 0` (`src/llama-model.cpp:2548-2551`, commented "plus 1 for the
  output layer"). With no `-ngl`, that is the default value.
- The summary at `:2120-2134` prints
  `min(n_gpu_layers, max_offloadable_layers) / max_backend_supported_layers`, where both
  maxima are `n_layer_all + 1`. It is gated on `llama_supports_gpu_offload()`
  (`src/llama.cpp:102-109`), which returns true if a GPU or iGPU exists **or an RPC
  backend is registered**. The CPU build ships `ggml-rpc.dll`, so the message prints.

On a CPU-only machine, `--fit` therefore "succeeds" by deciding everything fits in host
memory, sets `n_gpu_layers` to all, and the log claims full GPU offload.

**Consequence for NeuroWare:** never parse `offloaded X/Y` — or `n_gpu_layers` — as the
actual placement. Read the per-layer `assigned to device` lines, or (better) compute the
split from the model and the capability profile, the way the dispatcher does. This also
means `--fit` is not a reliable oracle for "how many layers fit", which strengthens the
case for our own planner rather than weakening it.

---

## What this means for NeuroWare

1. **A legacy backend is small.** Three required function pointers plus a device and a
   buffer type (`llama-cpp-backend-map.md` §4). The runtime does not need to be forked.
2. **Do not rebuild the fit.** `--fit` already computes `n_gpu_layers` from free device
   memory, on by default, and can already split a layer across devices. NeuroWare's
   planner should either *drive* it (`--fit`, `--fit-target`, `--fit-min-ctx`) or
   replace it with something it cannot do: activation/neuron-aware, latency-aware,
   KV-growth-aware planning.
3. **Passing `-ngl` silently disables the fit** (`fit.cpp:550`). Any NeuroWare plan
   that emits `-ngl` is also turning off llama.cpp's own sizing. That interaction must
   be deliberate and documented.
4. **The scheduler has three real extension points** (`set_tensor_backend`, the
   copy/realloc callbacks, and the split/galloc path). A neuron-level offload policy
   would live in the third.
5. **The CUDA guard vocabulary is the exact reason this GPU is unusable** — no Kepler
   macro exists, and the build list starts at 50. The port is well-bounded.

## Open items

- The `+1` layer convention is **deliberately not** applied in `neuroware/dispatch.py`:
  reporting `block_count` (24) rather than `block_count + 1` (25) keeps the planner one
  layer more conservative than llama.cpp's own count. Revisit only if a plan OOMs.
- The `--fit` experiment is done (see above). What remains untested is `--fit` with a
  real accelerator present — not observable on this machine.
- The community Kepler patch has not been read against this tree; item 7 above
  (MSVC adaptation) is unquantified.
