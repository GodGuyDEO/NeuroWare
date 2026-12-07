# Development history — Linux port and test run

This file is the record of what was done to the NeuroWare prototype on this
machine: the layout it ran on, what was found broken, and every fix applied.
It is written so it can be replayed against the source tree at
`/mnt/project2/NeuroWare`.

---

## 0. Why a copy

The source lives on `/mnt/project2` (spinning disk, btrfs). The test copy went
to the root SSD so the **disk tier is measured on different physical media
than the model files** — otherwise `bench`'s disk number describes the platter
the models sit on, not the machine's disk path.

```
SOURCE   /mnt/project2/NeuroWare          (untouched by this work)
TEST     ~/neuroware-test    (/dev/sdb1, btrfs, ssd)
```

Only these were copied: `neuroware/ tests/ docs/ README.md LICENSE
pyproject.toml pack/ .gitignore`. `models/` and `bin/` were symlinked rather
than duplicated (5.5 GB of GGUF + 62 MB of Windows PE binaries).

---

## 1. Test-bed layout (as recorded)

| | |
|---|---|
| OS | Parrot Security 7.4 (Debian 13), kernel 7.1.13+parrot7-amd64 |
| CPU | Intel Core i7-4820K @ 3.70 GHz — 4c/8t, Ivy Bridge-EP |
| CPU flags | `sse4_2`, `avx` present; **no** `avx2`, **no** `fma` |
| RAM | 31.26 GB total, ~26 GB available |
| GPU 0/1 | Quadro GP100 (GP100GL, 0x15f0), sm_60, 16384 MiB each |
| Driver | NVIDIA 555.58.02 |
| Vulkan | instance 1.4.309; hardware devices report 1.3.278 (+ llvmpipe 1.4.354) |
| OpenCL | 1 platform "NVIDIA CUDA", OpenCL 3.0 CUDA 12.5.85, 2 devices, 56 CU, 15.89 GB |

Storage: `/` = /dev/sdb1 btrfs ssd 932 G; project1-3 on /dev/sdc, /dev/sda,
/dev/sdd (btrfs, independent, no RAID).

Callee used: `~/llm/llama.cpp/build/bin/llama-cli`,
version 0.9.0-dev build 1 commit `5676dfb`, Release, `GGML_CUDA=ON`,
`CMAKE_CUDA_ARCHITECTURES=60`. This is **newer** than the build the project
documents (`b12383` / `c56be86`) and it does support sm_60.

Python: system 3.13.5 for the first pass; a fresh venv at
`~/neuroware-test/.venv` with numpy 2.5.4, pyopencl 2026.1.5,
moderngl 5.13.0, onnx for the second.

---

## 2. Baseline before any change

### Verified

- `python3 -m unittest discover -s tests` → **77 tests, OK**, exit 0.
- CLI works end to end on Linux for: `--version`, `probe`, `plan`, `bench`,
  `bandwidth`.
- GGUF reader correct on all four real models (arch, layers, heads, experts,
  file_type).
- KV bytes per token exact by hand-check: qwen2.5-0.5b 12288, LFM3 22528
  (per-layer array summed), OLMoE 131072.
- `model_layout()` exact: OLMoE expert_bytes 3.6328 GB matches an independent
  offset walk of the tensor index.
- `promote` parses the real imatrix trace: 16 layers × 64 experts.
- llama.cpp docs accurate: spot-checked `ggml-backend.cpp:810-813`
  (`ggml_backend_supports_op`), `ggml-backend.h:197`
  (`ggml_backend_dev_supports_op`), `llama-model.cpp:1778`
  (`i_gpu_start`).
- `bench` discloses that its disk read may be page-cached. Correct behaviour.

### Actually broken (Linux)

1. **Every sensor was Windows-only.** GPU enumeration = WMI/PowerShell;
   Vulkan probe = `C:\Windows\System32\vulkan-1.dll`; OpenCL = `OpenCL.dll`;
   CPU features inferred from model-string regexes. On this box that produced:
   `gpu: none detected`, `cpu: unknown`, `avx=False avx2=False fma=False`,
   `opencl: absent (windows-only probe for now)`, `vulkan: absent
   (windows-only probe)` — while `nvidia-smi` listed two GPUs, Vulkan reported
   three devices, OpenCL listed two, and `/proc/cpuinfo` had `avx`.
   A profiler that cannot see its own host is the defect that matters most.

2. **`_find_llama()` prefers a Windows `.exe`.** It tries `bin/llama-cli.exe`
   first, and `bin/` contains only PE binaries. On Linux `plan` therefore
   prints `/mnt/project2/NeuroWare/bin/llama-cli.exe` as the command and
   reports it found; `run` would try to exec it and fail.

3. **`-ngl` off-by-one.** `llama-model.cpp:1778`:
   `i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0)`. The `+1` is the
   input layer, which stays on CPU. `-ngl 14` on an 80-layer model puts **13**
   blocks on device, but the planner reports `layers on GPU: 14/80` and
   `gpu_range 67-80`.

4. **`bench`'s only accelerator-measurement path is DirectML.**
   `COMPUTE_PATHS`/`directml` come from `vram_streaming_gb_s()`, which needs
   onnxruntime + DmlExecutionProvider. Off Windows the verdict is always
   "not enough measured paths to choose one". `format_bench` then renders
   garbage: *"A copy reached 0.0 GB/s while the Q4 GEMV ... reached None GB/s."*

5. **GGUF reader edge cases.** Truncated file returns a partial profile with
   `architecture: unknown` instead of raising; corrupt `kv_count` yields
   `layers: None`; passing a directory raises uncaught `IsADirectoryError`.

6. **Packaging dead on this box.** `.venv` in the source tree is a Windows venv
   (`pyvenv.cfg` → `C:/Users/user\...`), so `pack/build.sh` cannot run.
   `dist/NeuroWare.exe` predates the last `cli.py` edit by ~17 minutes.

### Claim mismatches

- README "standard library only. No third-party packages." while
  bench/bandwidth/promote import numpy/onnxruntime/pyopencl/moderngl.
- `docs/hardware-findings.md` cites a `gguf-introspection` skill that is not
  in the repo.
- "49.6 MB" exe = decimal MB; actual 47.3 MiB.
- `models/`, `bin/`, `.downloads/` are gitignored but required — a clone has
  no models and no runnable llama binary.

---

## 3. Fixes applied to the test copy

### 3.1 New module: `neuroware/linux_probe.py`

POSIX implementations filling the same profile slots:

| slot | source | why it is trustworthy |
|---|---|---|
| CPU name/cores/threads | `/proc/cpuinfo` (distinct physical-id/core-id pairs) | measured |
| SIMD flags | `/proc/cpuinfo` `flags` field | measured, replaces the regex guess |
| max clock | `/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq` | measured |
| NVIDIA GPUs | `nvidia-smi --query-gpu=compute_cap,name,memory.total,driver_version` | driver-reported |
| Vulkan | `libvulkan.so.1` via ctypes | same calls the Windows probe makes |
| OpenCL | `libOpenCL.so.1` via ctypes | same calls the Windows probe makes |

`gpu_info_linux()` returns the same shape as `probe.gpu_info()`, so
`dispatch.plan()` consumes it unchanged.

### 3.2 Hooked into the existing entry points

`probe.cpu_info()` and `probe.gpu_info()` branch on `sys.platform != "win32"`
and delegate; `backends.opencl_info()` likewise. Every branch wraps in
try/except and returns `present: False` + reason, preserving the
never-raise contract. Windows paths are untouched.

### 3.3 Vulkan device selection bug (found during this work)

The original Windows probe picks `max(devices, key=apiVersion)`. On a mixed
system that selects **llvmpipe / lavapipe** — a CPU rasteriser reporting the
*loader's* version (1.4.354) — over a real GPU reporting 1.3.278. Fixed in
`linux_probe.vulkan_info_linux()` by ranking on `(device_type, -apiVersion)`
so only `DISCRETE_GPU`/`INTEGRATED_GPU` compete, and exposing `gpu_devices`
separately. Same class of bug exists in the Windows `probe.vulkan_info()`
(max over apiVersion) and should be fixed there too.

### 3.4 README framing

Added a "What we are actually testing" section stating the real premise: drive
the function unit the hardware *has*, not the mainstream one — integer texture
math when fp16/fp8 is absent, OpenGL/OpenCL when Vulkan < 1.2, OpenCL/CPU-SIMD
when the CUDA floor is unmet, host-RAM pooling when VRAM is small.

---

## 4. Results after the fixes

`probe` on this box now reports:

```
os        : Linux 7.1.13+parrot7-amd64 (build None, x86_64)
cpu       : Intel(R) Core(TM) i7-4820K CPU @ 3.70GHz  cores=4 threads=8
            avx=True avx2=False fma=False [cpuinfo-flags]
ram       : 31.26 GB total, 26.3 GB free
gpu       : Quadro GP100  vram=16.0 GB  cc=6.0 (nvidia-smi)  driver=555.58.02
vulkan    : present 1.3.278
opencl    : NVIDIA CUDA | Quadro GP100 | OpenCL 3.0 CUDA | GPU | cu=56 mem=15.89GB  (×2)
directml  : absent
runtimes  : llama-cli, llama-server, ollama
backends  : vulkan, cpu
blockers  :
  - compute capability 6.0 below llama.cpp stock CUDA floor (sm_75)
```

Tests: **77 / 77 still pass**.

### 4.1 The benchmark can now actually measure an alternate path

With pyopencl + moderngl installed, `bench` measures compute-capable reads:

| path | GB/s | note |
|---|---|---|
| ram | 29.07 | parallel streaming read |
| disk | 4.67 | sequential read |
| opencl | 137.5 | global-memory read |
| opengl | 270.2 | texture fetch R32F |
| opengl_q4 | 102.4 | unpack 8 nibbles + MAC per 32-bit texel |
| directml | n/a | onnxruntime absent |

verdict: `opengl_q4 measures 3.52x host memory ... plan against the lower one.`

This is the project's thesis working: a real Q4 GEMV on a sm_60 GPU measured
at **102 GB/s**, 3.5× host RAM, using a path (OpenGL fragment shader) that the
stock CUDA/Vulkan runtimes do not offer this card.

### 4.2 llama.cpp itself has no Vulkan backend in the installed build

`CMakeCache.txt`: `GGML_VULKAN:BOOL=OFF`, `GGML_OPENCL:BOOL=OFF`,
`GGML_CUDA:BOOL=ON`. Only `libggml-cuda.so` is built; `ldd bin/llama-cli`
shows libggml-cuda, libcudart, libcuda — no vulkan, no OpenCL.

So the planner's `backends: ["vulkan", "cpu"]` is **aspirational**: Vulkan 1.3
is present and usable by the OS, but llama.cpp here would need a separate
Vulkan-enabled build. `cuda_usable` is also False because of the sm_75 rule,
even though this particular build compiles for sm_60 and runs CUDA fine:

```
$ ./bin/llama-bench -m Tiny-Moe.Q4_K_M.gguf -ngl 99 -t 4
ggml_cuda_init: found 2 CUDA devices (Total VRAM: 32533 MiB):
  Device 0: Quadro GP100, compute capability 6.0, VMM: yes, VRAM: 16266 MiB
  Device 1: Quadro GP100, compute capability 6.0, VMM: yes, VRAM: 16267 MiB
| llama ?B Q4_K - Medium | 85.74 MiB | CUDA | 99 | pp512 | 11634.20 t/s |
| llama ?B Q4_K - Medium | 85.74 MiB | CUDA | 99 | tg128 |   525.48 t/s |
```

This is the most important finding for the engine: **capability tables lie**.
A locally-built llama.cpp targets `CMAKE_CUDA_ARCHITECTURES=60` and drives both
GP100s; the planner's static "sm_75 floor" rule declares the card unusable.
The rule encodes an upstream default, not a property of the silicon.

---

## 5. Still open (not fixed here)

- `-ngl` off-by-one in `tiers.compute_placement` / `format_placement`.
- `_find_llama()` `.exe` preference; no Linux llama binary resolution.
- `bench`'s accelerator paths are Windows-shaped even where a POSIX equivalent
  exists — `path_opencl()`/`path_opengl()` already work via pyopencl/moderngl,
  but they are gated on packages, not on the platform.
- `format_bench` must render the all-absent case without `None`/`0.0`.
- GGUF reader should raise (or return a marked error) on truncated/corrupt
  headers instead of returning a partial profile.
- The Vulkan `max(apiVersion)` bug in the shipped `probe.vulkan_info()`.
- Windows build/packaging path not exercised here.

---

## 6. Files changed in the test copy

| file | change |
|---|---|
| `neuroware/linux_probe.py` | new — POSIX CPU/GPU/Vulkan/OpenCL sensing |
| `neuroware/probe.py` | `cpu_info()` and `gpu_info()` delegate on non-Windows |
| `neuroware/backends.py` | `opencl_info()` delegates on non-Windows |
| `README.md` | added "What we are actually testing" |
| `docs/testbed-layout.md` | new — machine + storage layout |
| `docs/dev-history-linux-port.md` | this file |

Test copy location: `~/neuroware-test`
