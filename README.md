# NeuroWare

![NeuroWare banner](assets/banner.png)

Inference planning and distribution for **sub-optimal and legacy hardware**.

## What we are actually testing

The premise is not "offload more layers". It is that a GPU (or CPU) can be
driven through **whichever function unit it actually has**, even when the
mainstream path is unavailable:

| hardware property | mainstream route | alternate route this project tests |
|---|---|---|
| no fp16 / fp8 (Kepler, Pascal) | fp16 tensor core | integer texture fetch + unpack in-shader |
| no Vulkan >= 1.2 | Vulkan backend | OpenGL fragment shader / OpenCL kernel |
| CUDA floor not met (sm_75+) | CUDA backend | OpenCL, or CPU with SIMD |
| VRAM too small for the model | give up / swap | pool weights in host RAM, GPU as accelerator |

So the planner must decide **per path**, by measurement, not by capability table.
A copy is not a GEMV: only a number from a kernel that unpacks quantised
weights *and* multiplies is worth planning against.

Mainstream runtimes assume a modern GPU with current drivers and a recent
Vulkan. NeuroWare assumes the opposite: a machine with plenty of system RAM,
an old or embedded GPU, an obsolete driver, and no budget for new silicon. It
probes the machine, decides what will actually work, and emits a launch plan
it fits the hardware instead of fighting it.

## What it is

```
neuroware-probe      hardware capability profile  (neuroware.profile/2)
neuroware-tiers      profile + GGUF model     ->  memory-tier placement (neuroware.placement/1)
neuroware-dispatch   profile + GGUF model     ->  launch plan (neuroware.plan/2)
neuroware-core       the inference engine (NeuroWare's own; see core/ and docs/engine.md)
neuroware-serve      model serving layer (later)
neuroware-finetune   quant + LoRA recipes (later)
neuroware-exotic     plugin backends for odd silicon (later)
```

The base system is `probe` + `dispatch` + a CLI, plus `core/` — NeuroWare's own
inference engine. The engine reads GGUF itself, keeps its own KV cache and runs
its own forward pass; it has no build-time or runtime dependency on llama.cpp.

llama.cpp appears in this repository in exactly two roles:

- **as a test oracle.** `core/ggml_ref.cpp` compiles ggml's own `ggml-quants.c`
  and diffs our dequantization against it, element by element, on real model
  bytes. That is the only place ggml code is built, and it is never linked into
  the engine.
- **as a reference for the planning layer.** `docs/llama-cpp-internals.md` maps
  the seams the planner reasons about, and `backend/` holds the ggml backend
  plugin that was used to validate the shader kernels before they were
  reimplemented behind our own interface.

Earlier revisions vendored llama.cpp as the runtime. That is no longer the
case: the runtime is `core/`, and the engine's kernels are verified against
ggml rather than borrowed from it.

## Install

Python 3.10+, standard library only. No third-party packages.

```bash
cd NeuroWare
python -m neuroware --version
```

Point it at a llama.cpp binary with `NEUROWARE_LLAMA_BIN`, or drop `llama-cli`
into `bin/` next to this README.

### The engine (`core/`)

C++17, standard library only — no GL headers, no third-party libraries. GL and
EGL entry points are resolved with `dlopen` at run time, so it builds on a
machine with no GL development package and reports a clean "unavailable" rather
than failing to compile.

```bash
g++ -std=c++17 -O2 -I core core/bench.cpp core/engine.cpp -o /tmp/nw-bench -ldl
core/build.sh models/<model>.gguf        # correctness, both devices
```

### Reference virtualenv

The USB stick carries a known-good environment at `.venv-reference/` (CPython
3.13.5 + numpy, moderngl, pyopencl, onnx). You need it only for the accelerator
probes — the planning layer and the engine run on a bare interpreter.

A venv is **not** relocatable: it records absolute paths in `pyvenv.cfg`, in the
`bin/python3` symlink and in every shebang under `bin/`, and its compiled
extensions are tied to CPython 3.13 / x86-64. Copy it off the stick, then
repair it:

```bash
cp -R /mnt/usb/NeuroWare-dev/.venv-reference ~/NeuroWare-dev/.venv-reference
sh ~/NeuroWare-dev/tools/venv-reference.sh ~/NeuroWare-dev/.venv-reference
~/NeuroWare-dev/.venv-reference/bin/python -m unittest discover -s tests -q
```

See **`docs/venv-guide.md`** for what is inside, why a verbatim copy breaks, and
what to do on a target with a different Python or architecture.

## Usage

```bash
# What can this machine actually do?
python -m neuroware probe
python -m neuroware probe --json --out profile.json

# What should I run, and how?
python -m neuroware plan -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf

# Where will each part of the model actually live?
python -m neuroware tiers -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf

# What is each memory tier actually worth, in GB/s?
python -m neuroware bandwidth -m models/LFM3-1.7B-Q4_K_M.gguf

# Benchmark every path this machine has, and get a verdict
python -m neuroware bench --out bench-this-machine.json

# Does promoting frequently-used experts into VRAM actually pay off?
python -m neuroware promote -t imatrix.gguf -m models/OLMoE-1B-7B-Q4_K_M.gguf --vram-gb 3

# Plan it, then run it
python -m neuroware run -m models/model.gguf --dry-run
python -m neuroware run -m models/model.gguf
```

`plan` prints the backend choice, how many layers fit in VRAM, the KV-cache
cost, thread count, the exact command, and the reasoning behind every choice.

`tiers` answers the placement question directly — which transformer blocks sit
in VRAM, which stay in host RAM, how much pages in from disk, and which tier
will limit throughput.

`bandwidth` measures what each tier is worth in bytes per second, which is what
makes placement *adaptive*: decode reads the weights about once per token, so a
tier's tokens-per-second is `bandwidth / model_size`. A slow accelerator is
worse than none, and the planner should say so rather than offloading merely
because a GPU exists.

`promote` answers the "rotating active parameters" question with numbers instead
of intuition. It takes a per-expert routing trace — `llama-imatrix
--output-format gguf` counts, for every expert, how many token slots were routed
to it — and compares placement policies against measured tier bandwidth. On this
machine, with OLMoE-1B-7B (64 experts, 8 active), *filling* VRAM with experts is
worth up to 1.35x, while *choosing the right* experts adds only 1-8% on top.

`bench` is the portable one: it measures every memory and compute path the
machine has — host RAM, disk, DirectML, OpenCL, OpenGL texture fetch, and a real
Q4 GEMV kernel that unpacks and multiplies — each with its method recorded, and
emits a single JSON report (`neuroware.bench/1`) that can be diffed between
machines. Run it on any box to answer "what can this thing actually do" instead
of guessing from its specifications.

Together these are the planning layer for the "pool the model in system RAM, use
the GPU as an accelerator" case: the GPU does not need to hold the model, only
enough of it to keep the host from being the bottleneck.

## Design rules

- **Measure, then label.** Anything inferred (rather than read from the OS or
  the driver) is tagged with a `source` field.
- **Never raise on a missing sensor.** An unknown GPU is a plan with no
  offload, not a crash.
- **Be conservative.** The per-layer estimate deliberately over-estimates, so
  the dispatcher under-offloads rather than OOMing.
- **Hard memory cap.** A model plus its context is never planned to use more
  than 75% of total system RAM, and never more than what is actually free.
- **Offload conditionally.** An accelerator is used only when it measures
  faster than host memory at the decode shape (batch-1 matrix-vector, i.e.
  bandwidth-bound). Otherwise the planner declines it and says why — a slow
  accelerator is worse than none.
- **Keep the profile diffable.** Small JSON, stable schema, so two machines can
  be compared without reading prose.

## Portable executable

```bash
pack/build.sh          # writes dist/NeuroWare.exe
```

A single self-contained 49.6 MB Windows executable — interpreter, `neuroware`,
and the probe dependencies (numpy, onnxruntime-directml, pyopencl, moderngl)
included. Copy it to any Windows machine and run `NeuroWare.exe bench`; no
Python install needed.

Verified self-contained: it runs from any directory and still measures every
path with the project's `.venv` renamed away. See `docs/packaging.md` for the
caveats — the accelerator paths still need the *target's* GPU drivers.

## Internals

`docs/engine.md` is the engine: the GGUF reader, the device interface, the
quant kernels and the compute shader, with the two-oracle verification method.
`docs/engine-status.md` is the running handoff: current state, reproduce
commands, measured baseline, and next steps.
`docs/llama-cpp-internals.md` maps the four seams NeuroWare touches — backend
interface, tensor→device assignment, scheduler/allocator, and CUDA arch guards —
against a pinned llama.cpp source checkout, with `file:line` references.
`docs/llama-cpp-backend-map.md` is the full backend-interface reference.
`docs/hardware-findings.md` records measured results from the test bed, with the
method stated for each — including the DirectML precision wall that gates the
GPU payoff on kernel work rather than scheduling.
`docs/pascal-sli-unlock.md` is a parked note on the 4-way SLI question for the
four TITAN X cards on `chassis-pascal`: what the bridge is, why NVIDIA only ever
enabled 3-/4-way Pascal SLI for benchmarks, and what would have to be true for
it to matter.

## Tested on

| Machine | CPU | RAM | GPU | Result |
|---|---|---|---|---|
| Dell M17x R3 | i7-2960XM (AVX, no AVX2) | 32 GB | GTX 670MX 3 GB, sm_30, driver 418.96 | CPU-only plan; CUDA blocked (sm_75 floor), Vulkan blocked (1.1.95 < 1.2); **OpenGL 4.6.0 with compute shaders**, measured 2026-11-16 — see `docs/windows-benchmark-setup.md` |
| Dell M11x R2 | i5-520U (2c/4t; **no `avx` flag exposed**) | 3.6 GB | GT 335M (nouveau, GL 3.3 core) + Intel HD (GL 2.1, no core) | CPU-only; engine core test **10/10 on CPU**; both GPUs below the engine's GL floor — see `results/machines/` |

Models actually loaded and run through a generated plan:

| Model | Quant / size | Layers | Plan | Measured |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | Q4_K_M, 0.458 GB | 24 | all blocks on host, resident | 27.8 t/s prompt, 8.4 t/s generation |
| LFM3 1.7B | Q4_K_M, 1.024 GB | 24 | all blocks on host, resident | 13.2 t/s prompt, 6.1 t/s generation |
| OLMoE-1B-7B-Instruct | Q4_K_M, 3.924 GB | 16 | all blocks on host; 64 experts/layer, 8 active | 16.3 t/s prompt, 15.9 t/s generation |

## Per-machine test battery

One command runs every test the project has on a machine and writes a record —
hardware specs, the card's compute functions, the INT8/FP16/texture/shader
compute paths, model runs through Ollama, llama.cpp and NeuroWare, and every
command from this README:

```bash
sh tools/machine_test.sh --label "$(hostname)"
# -> results/machines/<label>-<stamp>/SUMMARY.md, plus results/machines/INDEX.md
```

A step that cannot run is recorded in `FAILED.txt` with the reason, never
skipped silently. Protocol and record layout: `docs/machine-test-protocol.md`.

## Roadmap

1. **Base** (this) - probe, GGUF reader, dispatcher, CLI.
2. **Engine** - `core/`: GGUF loader, quant kernels, CPU + GL compute-shader
   devices. Weights and their GEMV are done and verified; the remaining
   forward-pass ops (norm, softmax, RoPE, attention, MLP) and the KV cache are
   next.
3. **Scheduler** - FlexGen/PowerInfer-style dynamic and neuron-level offload for
   the 8-16 GB VRAM band, where static `-ngl` leaves performance on the table.
   *(the static tier planner that feeds it is done: `neuroware tiers`)*
4. **Serve** - Modelfile-compatible server with the plan baked in.
5. **Exotic** - FPGA and NPU backends.

## Notes on exotic accelerators

SHA-256 mining ASICs are fixed-function preimage-search engines. They cannot
evaluate a function, so they cannot run a neural network; the honest uses are
verifiable randomness, search, and consensus. Reprogrammable silicon (FPGA)
is the substrate where "repurpose old mining hardware for inference" actually
works. See `docs/exotic-accelerators.md` for the full argument.

## Licence

MIT. See `LICENSE`.
