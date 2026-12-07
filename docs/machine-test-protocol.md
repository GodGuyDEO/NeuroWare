# The per-machine test battery

One command runs every test the project has on a machine and writes a record:

```bash
sh tools/machine_test.sh                       # Linux / macOS
sh tools/machine_test.sh --python .venv-reference/bin/python --label "Dell M11x R2"
powershell -ExecutionPolicy Bypass -File tools\machine_test.ps1   # Windows
```

`results/machines/<label>-<utc-stamp>/` is the record. `SUMMARY.md` is the
one-page view; `results/machines/INDEX.md` is the table of every machine in the
sample. The raw files are the record — the summary only indexes them.

## What it measures, and why each is there

| section | answers | how |
|---|---|---|
| `hardware.json/.txt` | CPU model, cores/threads, **the flags the kernel exposes**, RAM total/available, every GPU with the loaded driver, DRI nodes, headless or not, disk free, toolchain, which probe packages import | `tools/machine_specs.py` (stdlib, read-only) |
| `functions.json/.txt` | which compute functions the card actually exposes — cpu/cuda/vulkan/opencl/opengl — and the recommended path | `python3 -m neuroware functions` |
| `gl-floor.txt` | GL version/renderer and the engine's own device line | `tools/gl-floor-probe.sh` (Linux) / `glprobe-win.ps1` (Windows) |
| `gl-devices.json/.txt` | **every** EGL device and the highest core GL each will grant — the headless case the two above cannot see | `tools/gl-device-enum.py` (Linux) |
| `gl-device-caps.json/.txt` | per device: GL identity, extension list, whether compute shader / SSBO / image load-store exist, and the resource limits | `tools/gl-device-caps.py` (Linux) |
| `compute/texture-bw.json/.txt` | texture fetch bandwidth **per EGL device** — tex GB/s and weight GB/s — with no GL 4.6 requirement, so a card the engine refuses can still be measured | `tools/texture_bw.py` |
| `compute/precision-paths.txt` | **INT8 and FP16** (plus fp32/fp8/Q4) on the **texture** path and the **shader** path, as tex GB/s *and* weight GB/s | `tools/precision_paths.py` |
| `compute/shader-paths.txt` | texture vs GL compute vs OpenCL, same weight traffic | `tools/shader_paths.py` |
| `compute/diag-compute-paths.txt` | attributes a compute slowdown to the operand layout, and measures the coalesced fix | `tools/diag_compute_paths.py` |
| `compute/core-test.txt` | the C++ engine's device agreement: quant types × CPU and GL, rmsnorm/softmax/SiLU | `core/build.sh <model>` |
| `compute/core-bench.json/.txt` | the engine's own GEMV throughput on the real model, CPU and GL | `core/bench.cpp` |
| `compute/neuroware-bench.json` | every memory/compute path with its method recorded | `python3 -m neuroware bench -m <model>` |
| `model-runs/ollama*` | a real generation through Ollama: version, model list, prompt + eval rate | `ollama run --verbose` |
| `model-runs/llamagpp-*` | `llama-cli --list-devices`, then `llama-bench -p 128 -n 16` (prompt and token t/s) | `bin/llama-cli`, `bin/llama-bench` |
| `model-runs/neuroware-*` | the plan and the dry run for the same model | `neuroware plan`, `neuroware run --dry-run` |
| `readme-tests/*` | every command in `README.md`, verbatim: probe, plan, tiers, bandwidth, bench, promote, run | `neuroware <cmd>` |
| `FAILED.txt` | everything that could not run, naming the file that holds why | — |

## Rules

1. **A step that cannot run is a result, not a skip.** It goes in `FAILED.txt`
   with the file that holds the reason. An empty `FAILED.txt` means the whole
   battery ran — not that the machine passed.
2. **State the metric before the number.** `precision-paths` reports tex GB/s
   *and* weight GB/s because a denser format can stream more weights at a lower
   fetch rate. Quote the one that decides the question.
3. **Name files explicitly.** Hostnames repeat (`debian-host` is both the GP100
   workstation and a Dell M11x R2 here); `--label` exists so a record is never
   silently overwritten.
4. **Do not carry a number across working sets.** A rate from one machine is
   evidence for that machine.
5. **Probe, do not trust.** A CPU model string is recorded next to the flags
   the kernel exposes; a GPU next to the driver the OS loaded. On this host an
   `i5 CPU U 520` exposes **no `avx` flag**, and the planner correctly reports
   `avx=False` — the spec sheet would have said otherwise.
6. **Memory pressure changes the numbers.** On a 3.6 GB host the RAM streaming
   rate read **0.17 GB/s** while Ollama and a 0.5 GB probe buffer were resident,
   and **5.24 GB/s** a minute later; disk read 0.02 then 1.47 GB/s. Neither is
   "the" number. `hardware.json` records available RAM at the start of the run —
   if it is low, re-run before quoting a rate.

## Adding a machine to the sample

```bash
sh tools/machine_test.sh --label "<machine>"          # produces the record
# read results/machines/<label>-<stamp>/SUMMARY.md
```

Then add a row to `NeuroWare-findings/INDEX.md` pointing at the record. The
record itself lives in `NeuroWare-dev/results/machines/`; copy it into
`NeuroWare-findings/results/machines/` only if the findings tree is travelling
without the dev tree.

## Relationship to `tools/vendor_sweep.sh`

`vendor_sweep.sh` is the older, narrower sweep (environment, GL floor, the three
GL probes, `neuroware bench`). `machine_test.sh` runs all of that **plus** the
hardware record, the EGL device enumeration, the engine's own core test and
bench, the three model runtimes and every README command. Prefer
`machine_test.sh`; `vendor_sweep.sh` stays for the raw sweep layout it writes.

## Known gaps (2026-11-17)

- **Headless GL**: `gl-device-enum.py`, `gl-device-caps.py` and
  `texture_bw.py` enumerate EGL devices directly and need no display. The
  `moderngl` probes and the engine still need one: on a headless box the GL
  compute tests fail with `XOpenDisplay`/`eglCreateContext` — a probe limitation,
  not a hardware result. See `docs/headless-gl-probe.md`.
- **`moderngl` is GLX-only and default-device-only.** `precision_paths.py` and
  `shader_paths.py` call `create_standalone_context(require=460)`, so on a host
  whose real GPU is below GL 4.6 they measure llvmpipe and say nothing about the
  card. `texture_bw.py` is the probe for that case.
- **Windows**: `machine_test.ps1` mirrors the Linux battery but has not been run
  on a Windows target from the session that wrote it. Its first real run is
  the test of the script.
- **`promote`** needs a routing trace (`models/imatrix.gguf`), which is not
  carried; it is recorded as skipped rather than faked.
