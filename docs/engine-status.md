# Engine status — handoff

Last updated: **2026-11-24**. Authoritative current state: `AGENT-PROJECT-PROMPT.md`
(this file is a handoff note and has drifted before — check the prompt doc).

## Where it stands

NeuroWare's engine is `core/` — its own GGUF reader, its own kernels, its own
devices. It does **not** link or vendor llama.cpp. ggml is compiled only as a
test oracle (`core/build_ref.sh`) and never enters the engine.

Working and verified:

- GGUF reader (header, KV, tensor index, data section, 32- and 64-bit lengths).
- Quant kernels: **F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K,
  Q6_K** — dequantization matches ggml **exactly** on real model bytes.
- GEMV `y = W·x` on CPU and GL, **resident and tiled** (row-streamed).
- Rowwise ops on CPU and GL: **RMSNorm, softmax, SiLU**.
- Both paths build with C++17 + stdlib only; **no GL headers needed**.

Not built yet: **other pretokenizer dialects**. The engine now tokenizes text with
byte-level GPT-2 BPE behind a `qwen2` pretokenizer, decodes back, and samples
(greedy / temperature / top-k / top-p). Only `tokenizer.ggml.pre = qwen2` is
implemented; anything else is reported as unsupported rather than guessed.

Since the 2026-11-16 note above was written, these landed:

- **Attention + KV cache + MLP + residuals + RoPE + forward pass → logits**
  (2026-11-19): CPU-vs-GL max_rel 3.6e-06, argmax MATCH on qwen2.5-0.5b; oracle-
  validated against llama.cpp (corr 0.9992, identical top-5) and greedy generation
  verified token-for-token.
- **Incremental KV decode** (2026-11-24): `prefill` / `step` / `reset` in
  `core/forward.{h,cpp}`. Generation went from O(n²) re-running the prefix to O(n);
  n=64 measured 61.8 s → 2.17 s (**28.5×**), incremental cost flat at ~29.5 tok/s,
  token sequences identical to the batch path. See `PROGRESS-LOG.md`.
- **Tokenizer + sampling** (2026-11-24): `core/tokenizer.{h,cpp}` reads the GGUF's
  own token/merge tables. Validated against llama.cpp's `/tokenize`: 16/16 fixtures
  exact and 400/400 lines of a real document identical. Regenerate the fixtures with
  `tools/gen_tokenizer_fixture.py`.
- **Texture route end-to-end correct** (2026-11-25): with `NW_GL_FORCE=texture`
  (GL 3.3) five defects were fixed — missing texture GEMV dispatch, non-accumulating
  `gemv_acc`, a silent same-target `glCopyBufferSubData` no-op, one-weight-texture
  residency, and a false `attention_available()`. Verified: 10/10 quant kernels,
  forward argmax MATCH (max_rel 1.66e-05), 16/16 generation ids, live text output.
  `core/test_texattn.cpp` is the new regression test. Speed on real pre-Pascal
  silicon is not yet measured. See `AGENT-PROJECT-PROMPT.md`.

## Reproduce (run these first each session)

```sh
cd ~/neuroware-test

# 1. device agreement: 9 quant types + real K-quant tensors + 3 rowwise ops
core/build.sh models/qwen2.5-0.5b-instruct-q4_k_m.gguf        # -> ALL OK

# 2. ggml dequant oracle (bar: max_abs 0)
core/build_ref.sh models/qwen2.5-0.5b-instruct-q4_k_m.gguf blk.0.ffn_down.weight 2

# 3. python planning layer (114 tests)
.venv/bin/python -m unittest discover -s tests -q

# 4. throughput + machine report
g++ -std=c++17 -O2 -I core core/bench.cpp core/engine.cpp -o /tmp/nw-bench -ldl
/tmp/nw-bench models/qwen2.5-0.5b-instruct-q4_k_m.gguf --save results/engine-bench-$(hostname).json
```

`core/build_ref.sh` needs a llama.cpp checkout; it defaults to
`~/llm/llama.cpp` and honours `NEUROWARE_LLAMA_CPP`.

## Baseline on this host (`debian-host`)

```
cpu      Intel(R) Core(TM) i7-4820K CPU @ 3.70GHz   (4c/8t)
device   GL(compute) [NVIDIA Corporation / Quadro GP100/PCIe/SSE2 / 4.6.0 NVIDIA 555.58.02]
model    qwen2.5-0.5b-instruct-q4_k_m.gguf, 485.2 MB of weights, 291 tensors

cpu (resident, scalar ref)   5.56 s/token -> 0.18 t/s
gl  resident                 0.021 s/token -> ~48 t/s upper bound
gl  streamed (all tiles)     0.136 s/token -> 7.3 t/s upper bound (3.5 GB/s)
upload calibration (128 MB): memcpy 7.4, glBufferSubData 1.8, mapped write 6.1 GB/s
```

Both engine figures are **GEMV-only upper bounds** — they exclude the missing
ops. The incumbent llama.cpp does **8.4 t/s generation** end-to-end on this
box for this model (README). So: streaming *everything* is roughly break-even;
the hybrid wins only while the cold fraction stays modest (~80% on these
optimistic numbers, less once the missing ops are counted).

Saved report: `results/engine-bench-debian-host.json`.

## Second host: chassis-pascal (192.0.2.20, Linux)

| | |
|---|---|
| OS | Parrot Security 7.4 (kernel 7.0.13+parrot7-amd64) |
| CPU | Intel Core i7-4820K @ 3.70 GHz (4c/8t) |
| RAM | 62 GB |
| GPU | **4× NVIDIA TITAN X (Pascal, GP102), 12 GB each**, driver 550.163.01 |
| disk | 477 GB btrfs (`/`, 356 GB free) |
| toolchain | g++ 14.2.0, Python 3.13.5 |
| carried tree | `~/Downloads/Neuroware/NeuroWare-dev` (20608 files) |
| models present | qwen2.5-0.5b, Tiny-Moe, LFM3-1.7B (all Q4_K_M) |

This is a **native Linux host**, so no port was needed: the current `core/`
synced over and built as-is. Verified there:

- `core/build.sh` → **ALL OK** (10/10 quant types on both devices,
  rmsnorm/softmax/SiLU), 8 consecutive runs. The fixture now carries a Q4_K
  tensor too, so the Q4_K shader path is covered without a real model.
- All three carried models → **ALL OK**: `Tiny-Moe.Q4_K_M`,
  `LFM3-1.7B-Q4_K_M`, `qwen2.5-0.5b-instruct-q4_k_m`.
- `core/bench` → **43.80 t/s resident, 8.61 t/s streamed (4.2 GB/s)**;
  calibration memcpy 7.5 / subdata 2.0 / mapped 6.1 GB/s, tiled upload 6.6 GB/s.
  Saved as `results/engine-bench-titanx.json`.
- `sh tools/venv-reference.sh .venv-reference` repaired the carried venv, then
  `.venv-reference/bin/python -m unittest discover -s tests -q` → **114 tests OK**.

**This host is what found two real bugs** that the GP100 + fixture combination
hid: the Q4_K shader offset and the softmax shared-array race. See
"Pitfalls already paid for".

Note the hostname is also `debian-host`, so name result files explicitly rather than
with `$(hostname)` or the two hosts' reports collide.

### The 4× TITAN X is not an SLI pool

The cards are **not** linked: `nvidia-smi topo -m` shows every GPU pair
connected only via `PHB` (PCIe host bridge), and `nvidia-smi -q` reports the SLI
fields as `N/A` — no NVLink, no SLI bridge. SLI is also a *rendering*
technology; it does not aggregate GPUs for OpenGL compute, and one GL context
lives on one GPU. So the engine uses **one** of the four here, and the 43.80
t/s figure is a single-GPU number. Using all four would need explicit
multi-device contexts (one per GPU), which the engine does not have.

### Cross-host comparison (qwen2.5-0.5b, 485.2 MB, GEMV-only upper bound)

| host | device | resident | streamed |
|---|---|---|---|
| debian-host (local) | Quadro GP100, driver 555.58.02 | 48.37 t/s | 7.56 t/s (3.7 GB/s) |
| chassis-pascal | TITAN X Pascal ×4, driver 550.163.01 | 43.80 t/s | 8.61 t/s (4.2 GB/s) |
| chassis-win | Quadro K2200 ×2 (Windows) | *unreachable* | *unreachable* |

The streamed number is the one that moves: the TITAN X pushes 4.2 GB/s against
the GP100's 3.7 GB/s. Resident is slightly *lower* on the TITAN X, which is the
compute-bound side, not the link — consistent with GP102 vs GP100 shader
throughput rather than a regression. Both are GEMV-only upper bounds.

## Fourth host: Quadro K2200 (chassis-win, Maxwell), 2026-11-16

`chassis-win@192.0.2.30` — Windows 10 Pro 19045, Xeon E5640, 144 GB,
**Quadro K2200** (Maxwell GM107, sm_50, 4 GB, driver 582.78, OpenGL 4.6.0).
Back online after being dark; the OpenSSH server was installed but stopped.

Built with the MSVC that was already on the box (`C:\BuildTools`), and it
surfaced two portability bugs:

* **`NOMINMAX` was never defined.** `windows.h` defines `min`/`max` as macros,
  so `std::min`/`std::max` in `bench.cpp` failed with `C2589: '(' : illegal token
  on right side of '::'`. Fixed in both `engine.cpp` and `bench.cpp`.
* **`build_win.bat` did not link `advapi32.lib`**, which `cpu_model()`'s registry
  reads need — `LNK2019` on `RegOpenKeyExA`/`RegQueryValueExA`/`RegCloseKey`.

| check | result |
|---|---|
| `nw-test-core` (10 quant types × CPU + GL, rmsnorm/softmax/silu) | **ALL OK** |
| `nw-test-core` on a real GGUF (Tiny-Moe, 12 blocks) | **ALL OK** |
| `nw-bench` Tiny-Moe (89.8 MB) | GL resident **8.26 t/s**, streamed 5.52; CPU 0.39 |
| `nw-bench` qwen2.5-0.5b (485.2 MB) | GL resident **2.90 t/s**, streamed 1.60; CPU 0.08 |

Raw reports: `results/engine-k2200-bench-{tinymoe,qwen}.json`.

### Cross-host engine throughput (qwen2.5-0.5b, 485.2 MB, GEMV-only upper bound)

| host | GPU | arch | resident | streamed |
|---|---|---|---|---|
| debian-host | Quadro GP100 ×2 | sm_60 | **48.33 t/s** | 7.43 |
| chassis-pascal | TITAN X ×4 | sm_61 | 43.88 | **8.51** |
| chassis-win | Quadro K2200 | sm_50 | 2.90 | 1.60 |
| M17X R3 | GTX 670MX | sm_30 | 0.60 | 0.57 |

## Fifth host: GTX 670MX (M17X R3, Windows) — the primary target, 2026-11-16

`GodGuy@192.0.2.40`, Windows 10 Pro 19045, i7-2960XM, 32 GB,
**GeForce GTX 670MX** (Kepler GK106, sm_30, 3 GB, driver 418.96, OpenGL 4.6.0).
This is the machine `docs/target-gtx675mx.md` is about — the card is a **670MX**,
not a 675MX.

**The engine runs here.** Built with mingw-w64 16.2.0 (WinLibs UCRT, no MSVC on
the box) and linked `-static -static-libgcc -static-libstdc++`, because the
default build dies at launch with `0xC0000135` (STATUS_DLL_NOT_FOUND) when the
MinGW runtime DLLs are not on `PATH`.

| check | result |
|---|---|
| `nw-test-core` (10 quant types × CPU + GL, rmsnorm/softmax/silu) | **ALL OK** |
| `nw-test-core models/Tiny-Moe.Q4_K_M.gguf` (12 blocks, real GGUF) | **ALL OK** |
| `nw-bench` Tiny-Moe (89.8 MB) | GL resident **3.81 t/s**, streamed 3.03; CPU 0.72 |
| `nw-bench` qwen2.5-0.5b (485.2 MB) | GL resident **0.60 t/s**, streamed 0.57; CPU 0.16 |
| same qwen model on the GP100 | 48.33 t/s resident, 7.43 streamed |

Raw reports: `results/engine-bench-tinymoe.json`, `results/engine-bench-qwen.json`.

Two things worth recording:

* The qwen figure is dominated by two matrices that a real decode would not run
  as GEMVs: `output.weight` (144.6 MB, 348 ms) and `token_embd.weight` (93.6 MB,
  356 ms) — together 42% of the token time. Treat the number as an upper bound
  with the same caveat as every other host.
* **Bug found and fixed:** `core/bench.cpp` wrote the model path into the JSON
  report without escaping, so a Windows path produced `"E:\NeuroWare-dev\..."`
  and the report failed to parse (`\N` is not a legal JSON escape). Linux never
  caught it because the path was relative with forward slashes. `json_escape()`
  now escapes `\ " \b \f \n \r \t`; verified locally with a backslash in the
  filename and on the target.

Related: `docs/shader-paths.md` §"Third machine" has the texture/compute
head-to-head on this card — the texture path beats the GL compute shader by
~7× on Kepler, so the engine's compute kernels are the wrong route here.

## Sixth host: Dell M11x R2 (`debian-host`, headless), 2026-11-17

| | |
|---|---|
| OS | Parrot Security 7.4 (kernel 7.1.13+parrot7-amd64) |
| CPU | Intel Core i5-520U @ 1.07 GHz (2c/4t; **no `avx` flag exposed**) |
| RAM | 3.63 GB |
| GPU | GT 335M (nouveau, GL 3.3 core) + Intel HD (GL 2.1, no core profile) |
| display | none (headless) |

**The engine runs on CPU only.** `core/build.sh` → fixture reader OK, CPU device
**10/10 quant types OK**; `GL device unavailable: eglInitialize failed`.

**That GL line is a probe failure, not a hardware fact.** `core/engine.cpp` and
`linux_probe.py` call `eglGetDisplay(EGL_DEFAULT_DISPLAY)`; with no `DISPLAY`
there is nothing to initialise. `tools/gl-device-enum.py` finds three EGL
devices: Intel HD (no core profile), **GT 335M (GL 3.3 core)** and llvmpipe
(GL 4.6 core). Both real GPUs are below the engine's floor, so `cpu` is still
the right plan — but the stated reason was wrong. Full write-up:
`docs/headless-gl-probe.md`.

**Throughput, CPU-only fallback** (`core/bench.cpp`, which used to return 2 when
GL was unavailable; it now continues on the CPU device and `--cpu` forces it):

| model | cpu |
|---|---|
| Tiny-Moe 89.8 MB | 3.477 s/token → 0.29 t/s |
| qwen2.5-0.5b 485.2 MB | 18.769 s/token → 0.05 t/s |

Full record: `results/machines/Dell M11x R2-20261117T044445Z/`.

## Cross-host state: chassis-win (Windows)

Second test host, measured 2026-11-16:

| | |
|---|---|
| OS | Windows 10 Pro 10.0.19045 |
| CPU | Intel Xeon E5640 @ 2.67 GHz (4c/8t) |
| RAM | 144 GB |
| GPU | 2× NVIDIA Quadro K2200, 4 GB each (driver 582.78, CUDA 13) |
| disk | C: 222 GB (10.7 free), D: 7.4 TB (7.4 TB free), E: exFAT 58.6 GB |
| carried tree | `C:\Users\chassis-win\Downloads\NeuroWare\NeuroWare-dev` (4373 files, has `MANIFEST.md5`) |
| toolchain | VS 2022 Build Tools had **no C++ workload / no SDK**; installed VCTools + Win11 SDK 10.0.22621 to `C:\BuildTools` (MSVC 14.44.35207) |

`core/engine.cpp` is now portable: `dlopen`/EGL on Linux, `LoadLibraryA` +
WGL (hidden helper window, `wglCreateContextAttribsARB`) on Windows. On Windows
the GL entry points must come from `wglGetProcAddress` — opengl32.dll exports
only OpenGL 1.1.

Verified there (MSVC, before the box went off the network): CPU 9/9 quant types
OK, GL 9/9 quant types OK, rmsnorm and SiLU OK. GL softmax was
`max_rel 0.716` — **now fixed and verified**.

## Softmax: root cause and fix

The rowwise softmax shader reduced the maximum into `part[0]`, then every lane
read `part[0]` directly. That write is lane-0 only, so the read was a data race
— and a race that only bites on some drivers. `sum_reduce()` already had the
barrier; the max reduction did not. Fixed by routing the read through
`read_lane0()` (`barrier()` + `memoryBarrierShared()`).

Measured after the fix:

| host | softmax max_rel |
|---|---|
| Linux, Quadro GP100 (EGL) | **5.64e-07** |
| Windows binary under wine, Quadro GP100 (WGL) | **5.64e-07** |

Both shaders also validate clean under `glslangValidator` (GLSL 4.30).

## Verifying a Windows build without the box

The box being unreachable is no longer a blocker for Windows work: mingw-w64 +
wine runs the Windows binary locally. See the `windows-build-verification`
skill for the loop and its pitfalls (staging the mingw runtime DLLs; wine's WGL
forwards to the host driver, so it proves the host-side Win32/WGL code and the
GLSL, not the target driver's codegen).

Local Windows-path run (wine): 9/9 quant types OK on both devices, rmsnorm /
softmax / SiLU OK, `ALL OK`; bench reports 48.26 t/s resident, 7.57 t/s
streamed on the GP100.

## Also fixed here: the Linux GL path had lost its EGL context

The port initially moved context creation into the Windows loader only, leaving
`Gl.load()` on Linux doing nothing but `dlopen` — every GL call returned zero,
which reported as "GL 0.0 has no compute shaders". Context creation is back in
the Linux `load()`. Separately, `eglChooseConfig` reports success even when it
matched no config, so the code now checks the config count (a zero count means a
null context, not a working device).

Local baseline restored: `results/engine-bench-debian-host.json` — 48.37 t/s
resident, 7.56 t/s streamed, 3.7 GB/s.

## Tomorrow: two machines

The user has **two hosts with very different layouts** to test on. On each:

```sh
core/build.sh <model.gguf>                     # correctness on that hardware
/tmp/nw-bench <model.gguf> --save results/engine-bench-$(hostname).json
```

Then diff the two JSON reports. What to look for:

- Does the GL device even initialise? If not, `bench` prints why — that is a
  result, not a failure. The CPU device still runs.
- GL renderer/version differ → the shader path may behave differently (this
  engine needs GL 4.3+ for compute).
- CPU model differs → the `cpu_*` number is a scalar reference and will move a
  lot; only the `gl_*` numbers compare across hosts.
- `gl_streamed` vs `gl_resident` ratio tells you how much the link costs on
  that machine; it was ~6x here.

## Next increments, in priority order

1. **Attention + KV cache.** Score (`Q·Kᵀ`), scale, softmax, weighted sum over
   V; KV cache growable per sequence. This is the last piece before a block runs.
2. **MLP wiring** (gate/up GEMV → SiLU → down GEMV) and residual adds.
3. **RoPE** on the q/k projections.
4. Then: tokenisation, a real end-to-end token, and only then a fair
   tokens/s comparison against the incumbent.

Do **not** start by optimising the GEMV kernel. It measures 23.5 GB/s against
~730 GB/s of HBM on this GP100, so there is headroom — but there is no forward
pass to accelerate yet, and correctness work should not wait on tuning.

## Pitfalls already paid for (do not re-pay)

See the `neuroware-engine` skill. The short list:

- GGUF **tensor** type ids are `enum ggml_type`, not `general.file_type`.
- `block_q5_0` is **22** bytes, `block_q5_1` **24** (not 20/22).
- Q5_0/Q5_1 high bit: `& 0x10` applies *after* the shift → bit `j+16`.
- Q6_K's `d` is the **last** 2 bytes; and the shader must index
  **super-block-local**, not row-global.
- **Q4_K and Q5_K share one shader branch; the `qs` offset was hardcoded to
  Q5_K's** (word 12) so Q4_K read 32 bytes too far. Now `is5 ? 12u : 4u`.
  Found by running a real Q4_K model on a second GPU; the fixture has no Q4_K.
- **Two reductions must not share one `shared` array.** Softmax's sum reduction
  intermittently read the max reduction's stale values, so the denominator was
  `sum(s) + sum(maxes)` and the output was uniformly scaled (max_rel 0.55,
  7/8 reps on a TITAN X, 1/50 on a GP100). Separate arrays fixed it: 0/250 on
  both. Tell: a *constant multiplier* across all elements ⇒ numerators right,
  denominator wrong.
- **A green fixture is not a green kernel.** The fixture carries no Q4_K tensor,
  so a whole shader path went unexercised. Run a real model, on a second GPU,
  before believing a kernel works.
- Never `GL_MAP_UNSYNCHRONIZED_BIT` on a buffer a prior dispatch still reads.
- Repack weights **once** (`prepare_streaming`), never per token.
- A `writeonly` SSBO cannot be read in the shader.

## Where things live

| path | what |
|---|---|
| `~/neuroware-test/core/` | the engine (C++17) |
| `~/neuroware-test/docs/engine.md` | full engine reference |
| `~/neuroware-test/docs/venv-guide.md` | the carried Python environment: what, why, how |
| `~/neuroware-test/results/engine-bench-debian-host.json` | this host's baseline |
| `~/neuroware-test/core/build_win.bat` | MSVC build + run on Windows (finds vcvars64, builds to `%TEMP%\nw-build`) |
| `/mnt/usb/NeuroWare-dev/.venv-reference/` | carried Python environment; repair with `tools/venv-reference.sh` |
| `/mnt/usb/NeuroWare-dev/` | portable dev tree; `sudo` to write, `md5sum -c MANIFEST.md5` to verify |
| `~/neuroware-test/backend/` | the ggml backend plugin (reference only, not used at run time) |
| `~/llm/llama.cpp` | reference checkout; only `core/build_ref.sh` compiles any of it |
