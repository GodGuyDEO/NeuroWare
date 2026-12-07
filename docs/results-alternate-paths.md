# The alternate-path experiment — measured results

The question this engine exists to answer: when a GPU lacks the mainstream
function unit, does an **alternate** path on the same silicon beat host memory?

Test machine: i7-4820K / 31 GB / 2× Quadro GP100 sm_60 / NVIDIA 555.58.02.
Callee: llama.cpp 0.9.0-dev `5676dfb`, CUDA build for sm_60.

---

## 1. Capability table vs reality

| source | says |
|---|---|
| NeuroWare planner (static rule) | `cuda_usable: False` — "compute capability 6.0 below llama.cpp stock CUDA floor (sm_75)" → plan **CPU only** |
| llama.cpp `--list-devices` | `CUDA0: Quadro GP100 (16266 MiB)`, `CUDA1: ... (16267 MiB)` |
| `llama-bench -ngl 99` | both devices used, 32533 MiB total VRAM |

The static floor is an **upstream default**, not a property of the hardware. A
locally configured `CMAKE_CUDA_ARCHITECTURES=60` build drives this card fine.
Any planner that trusts the table over the device will under-plan.

A second machine confirms it: **chassis-pascal** (i7-4820K / 62 GB / 4× TITAN X Pascal
sm_61 / driver 550.163.01), LFM3-1.7B Q4_K_M, ctx 4096, 4 threads:

| config | backend | pp512 | tg128 |
|---|---|---|---|
| `-ngl 0` | CPU | 801.82 t/s | **19.78 t/s** |
| `-ngl 24` | CUDA | 1042.24 t/s | **69.66 t/s** |

3.5× on sm_61, the same shape as the 4.7× on sm_60. Stored in
`results/backend-comparison-titanx.json`.

The planner now behaves: `neuroware functions` runs `llama-cli --list-devices`
and reports CUDA usable, and `neuroware plan` recommends `cuda`. One
inconsistency remained and is fixed — `neuroware tiers` never received the
functions report, so it kept using the static CUDA > Vulkan > CPU order and
reported `backend: vulkan` for the very model `plan` put on CUDA. Both
`tiers.pick_backend` and `compute_placement` now take the report, and the CLI
passes it; regression tests live in `tests/test_corrections.py`.

---

## 2. Measured: GPU offload wins by 4.7× on sm_60

qwen2.5-0.5B-Instruct Q4_K_M, 24 layers, ctx 4096, 4 threads:

| config | backend | pp512 | tg128 |
|---|---|---|---|
| `-ngl 0` | CPU | 4273 t/s | **40.5 t/s** |
| `-ngl 24` | CUDA | 8709 t/s | **189.1 t/s** |

Tiny-Moe Q4_K_M (12 layers), 4 threads:

| config | backend | pp512 | tg128 |
|---|---|---|---|
| `-ngl 0` | CPU | 7048 t/s | 166.4 t/s |
| `-ngl 99` | CUDA | 11816 t/s | **520.9 t/s** |

Generation speedup from full offload: **4.7×** (qwen) and **3.1×** (Tiny-Moe).
Decode is bandwidth-bound, so this is exactly the shape the project's own
`docs/hardware-findings.md` predicts.

---

## 3. The alternate compute paths, measured on the same card

NeuroWare `bench` with pyopencl + moderngl installed:

| path | GB/s | what it actually does |
|---|---|---|
| ram | 29.07 | parallel streaming read |
| disk | 4.67 | sequential file read |
| opencl | 137.5 | global-memory read |
| opengl | 270.2 | texture fetch, one texel per fragment |
| **opengl_q4** | **102.4** | unpack 8 nibbles + MAC per 32-bit texel |

`opengl_q4` is the honest number: it reads quantised weights, unpacks them and
multiplies. At **102 GB/s** it is **3.5× host RAM**, through OpenGL — a path
that does not need Vulkan ≥ 1.2 or CUDA at all. This is the engine's thesis
demonstrated: the function unit exists even when the mainstream ones do not.

`opengl` at 270 GB/s is a copy, not compute; the planner correctly refuses to
plan against it.

---

## 4. Where the planner still disagrees with measurement

Running `neuroware plan -m qwen2.5-0.5b...` with the fixed probe produces:

```
backend       : vulkan  (available: vulkan, cpu)
layers on GPU : 24 / 24
command       : bin/llama-cli -m ... -ngl 24 -c 4096 -t 4
```

Two problems, both confirmed against the real binary:

### 4.1 It plans Vulkan; this build has no Vulkan backend

`CMakeCache.txt`: `GGML_VULKAN:BOOL=OFF`, `GGML_OPENCL:BOOL=OFF`,
`GGML_CUDA:BOOL=ON`. `ldd bin/llama-cli` links libggml-cuda, libcudart,
libcuda — nothing Vulkan.

In practice the command still works, because llama.cpp falls back to CUDA and
the device is present. But the *labelled* backend is wrong: the plan claims a
path that does not exist in the runtime it is handed. `_pick_backend()` ranks
Vulkan above CUDA without asking whether the binary can serve either.

### 4.2 `gpu_range` is off by one

Plan prints `last 24 blocks on device (blocks 1-24)` for a 24-layer model.
llama.cpp computes `i_gpu_start = n_layer_all + 1 - n_gpu_layers`
(`src/llama-model.cpp:1778`) where the `+1` is the input layer, always on CPU.
So `-ngl 24` puts blocks **0-22** on device (23 blocks) and the input layer on
CPU. The planner's `layers_on_gpu: 24/24` over-counts by one, and its range
formula `layers + 1 - layers_gpu .. layers` is wrong at the boundary.

---

## 5. What this means for the engine

1. **Probe the runtime, not just the hardware.** The decisive fact here is not
   "sm_60" but "this llama.cpp was built with CUDA for sm_60". That is available
   from `llama-cli --list-devices` — a cheap probe that would have corrected
   the static rule entirely.
2. **The alternate path is real and large.** 3.5× over host RAM via a Q4 GEMV
   in a fragment shader, on silicon the capability tables write off.
3. **Capacity-only planning is visibly unverified.** The plan itself says
   "tier bandwidth not measured; the offload decision is capacity-only and
   unverified" — then proceeds to claim full offload. With `--measure-bandwidth`
   the decision could be grounded.
