# NeuroWare — vision

## The one-line version

Local AI inference that runs on **whatever hardware already exists** — including the
hardware the mainstream runtimes have written off.

## The problem

The mainstream runtimes assume a machine that is, by our standards, new:

- **Hard backend floors.** Prebuilt backends require CUDA sm_75+ or Vulkan 1.2 and
  silently fall back to CPU. A Kepler GTX 670MX, a pre-Vulkan-1.2 iGPU, or an old AMD
  card is not "slow" — it is *invisible*.
- **A GPU-shaped path.** They assume a model store, a layer count that fits in VRAM,
  a context that fits in the KV cache. When it does not fit, the answer is "use a
  smaller model", not "use a different plan".
- **One runtime.** If that runtime's backend does not support the silicon, there is no
  second option.

The result is that a great deal of perfectly functional compute — old laptops, old
workstation GPUs, DDR3-era Xeons, ARM boards, Intel Arc, AMD cards with abandoned
drivers — is treated as e-waste. It is not e-waste. It is **unaddressed compute**.

## The thesis

NeuroWare is not a new inference engine. It is a **dispatch layer** that:

1. **probes** what a machine actually has — accelerators, runtimes, memory tiers,
   instruction sets, driver versions;
2. **plans** the best configuration for a model on that machine — runtime, backend,
   quant, layer split, context, threads, and which memory tier holds what;
3. **drives** whichever runtime can actually execute that plan.

Everything is measured, everything inferred is labelled, and every plan states its
reasoning. A plan that is slightly slow is acceptable; a plan that crashes the runtime
is not.

## Non-goals

- We do not reimplement inference. llama.cpp, ONNX Runtime, tinygrad and ExecuTorch
  are the engines; we choose among them.
- No account, no cloud, no vendor lock-in.
- We do not promise that a 2012 laptop will run a 70B model quickly. We promise it will
  run *something* useful, and that it will tell you the numbers before you start.

## Design principles

- **Measure, then label.** Inferred facts carry a `source` field.
- **Degrade, don't crash.** A missing sensor yields a smaller plan, not an error.
- **Be conservative.** Under-offload rather than OOM.
- **Any architecture.** x86, x86-64, ARM32/64, RISC-V. Windows, Linux, macOS.
- **Any accelerator.** NVIDIA, AMD, Intel, Apple, Qualcomm — and "none" as a
  first-class option, not a failure.
- **Storage is a memory tier.** A fast NVMe (or Optane) is not "disk"; it is a place
  weights can live. Plan for it.

## Roadmap

1. **Base** — probe, GGUF reader, dispatcher, CLI. *(done)*
2. **Runtime matrix** — dispatch across llama.cpp, ONNX Runtime
   (DirectML / OpenVINO / CoreML), tinygrad (OpenCL 2.0 / QCOM / WebGPU), ExecuTorch
   (ARM).
3. **Memory-tier planner** — VRAM / DRAM / fast storage / swap, with bandwidth-aware
   placement of KV cache, dense layers, and hot vs. cold experts. *(static tier
   accounting done: `neuroware tiers`; bandwidth-aware placement is next)*
4. **E-waste profile** — a first-class low-capability tier with curated small models.
5. **One-file distribution** — a single static binary per platform; no Python, no pip.
6. **Serve** — a server that serves from whatever tier the plan chose.

## On exotic accelerators

A SHA-256 mining ASIC computes one thing: for a host-chosen 80-byte header, the first
nonce `n` with `H(header‖n) < target`. From that, exactly three tools can be built: a
brute-force search engine, a pseudo-random function (a random-feature generator), and a
proof-of-work engine.

So the honest version of "run a model on a miner" is a **hash-native model** —
weightless / random-feature / kernel machines whose forward pass is hashing rather than
matmul. That is a real literature and a real project, but its ceiling is a small
classifier, not an LLM, and a CPU is a better hash engine than the ASIC. We document
the boundary in `docs/exotic-accelerators.md` and keep the e-waste effort on silicon
that runs matmul: old GPUs and old CPUs.

## Success looks like

Someone points NeuroWare at a 2014 laptop, runs `neuroware plan`, and gets a working
configuration for a model that fits — with the numbers and the reasoning shown —
instead of a "your GPU is not supported" error.
