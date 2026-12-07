# NeuroWare — the "run on anything" roadmap

*Goal: an engine that runs usefully on the silicon mainstream runtimes abandon.
Not a faster llama.cpp — the universal fallback. Agreed 2026-11-19 (GodGuy + the agent).*

## The two levers
"Run on anything" decomposes into two orthogonal levers:

- **Lever A — device universality** (NeuroWare already has this): drive whatever
  compute exists — GL compute shaders, GL texture/ROP hardware, CPU. Capability-adaptive.
- **Lever B — make the compute cheap enough that weak hardware suffices** (the missing
  piece): a weight format + kernel so cheap that a bare CPU or an ancient GL card runs
  *usefully*. This is the BitNet lesson.

NeuroWare today attacks A only, with load-bound Q4/Q5 GEMV — which is why the GTX 670MX
manages 0.6 t/s. Lever B attacks the hardware requirement itself. Combine them and the
ternary path becomes the universal floor.

## Borrow from BitNet — algorithms, not code
`microsoft/BitNet` (bitnet.cpp, MIT) is the official framework for ternary 1.58-bit LLMs.
Kernels `I2_S` / `TL1` / `TL2` turn matmul into add/subtract + lookup-table ops. Verified
claims (README, 2026): **2.37–6.17× on x86, 1.37–5.07× on ARM**, 55–82% less energy, and a
**100B ternary model on a single CPU at 5–7 t/s** (reading speed). Reference model:
`BitNet-b1.58-2B-4T` (2.4B params, trained 4T tokens).

**Constraint (standing rule):** bitnet.cpp is built ON llama.cpp, which NeuroWare forbids
as a link/vendored/runtime dependency. So **borrow the algorithms, reimplement in `core/`
(C++17 stdlib) + GL shaders**: the ternary packing layout, the I2_S/TL1/TL2 LUT kernel
design, the add/subtract matmul. Use bitnet.cpp/ggml as the **correctness oracle** (the one
sanctioned use — build the quantizer, diff against it). Never vendor it.

**Model caveat:** ternary needs BitNet-family models (trained ternary). Naive ternarization
of an arbitrary GGUF collapses quality. This is a model family NeuroWare supports, not a
universal re-quantizer for existing models.

## Phases
### Phase 0 — fix the measurement floor (cheap, unblocks everything)
Fix `linux_probe.py` / `neuroware functions` to use EGL device-platform selection and prefer
hardware over llvmpipe, mirroring `core/engine.cpp`'s hardware pass. The chassis-main battery
proved that without this, every cross-vendor number is polluted by llvmpipe (the moderngl
probes reported 3800+ GB/s "compute" that was really the software rasteriser). You cannot
trust "run on anything" measurements until the probe names the real device.
- Also make the battery's moderngl probes device-aware, or rely on `texture_bw.py` (EGL) +
  the engine core-bench as the trustworthy GPU numbers.

### Phase 1 — the forward pass (open item #3)
Attention + KV cache, MLP wiring, RoPE, tokenizer, sampling. Until this exists NeuroWare is a
GEMV benchmark, not an engine — nothing generates end-to-end. Vendor-agnostic work. Standing
rule #5: do not tune GEMV before this exists.

### Phase 2 — the BitNet lever (the "run on anything" accelerant)
Add ternary (1.58-bit) support:
- GGUF reader for the BitNet ternary layout (I2_S) + per-group scales; a real ternary fixture
  tensor in `test_core` (put the bug back to prove the test fails — project pitfall).
- Add/subtract + LUT GEMV kernels on all three routes: CPU scalar/SIMD (where BitNet shines —
  makes CPU-only hosts practical), GL compute, GL texture (the pre-Pascal route).
- Correctness first (device-agreement vs the oracle); performance tuning waits for Phase 1.
- Fixture model: `BitNet-b1.58-2B-4T` GGUF.

### Phase 3 — lower the GL floor + widen the sample
Exercise the 4.6→4.3→3.3 context ladder on real sub-4.6 drivers (open item #5); auto-select
texture-vs-compute per device capability. Then the cross-vendor set (open item #6): the
**Arc Pro B60 pair as the first Intel record** (GL sidesteps the dead ipex-llm/SYCL backend),
AMD, ARM (venv rebuild). This is where "anything" is empirically proven.

### Phase 4 — serving layer (only if the ollama role is wanted)
API / model management / batching. Lower priority than the universal-fallback mission.

## Ordering / highest leverage
Phase 0 now (small, makes measurements trustworthy). Then Phase 1 + Phase 2 together: the
forward pass makes it an engine; the ternary lever makes it run on the weakest silicon.
Phase 3 widens coverage. Do those and "run on anything" has both halves.

## Honest blockers
- Cross-arch GL-compute performance is unpredictable (Turing measured ~4.4× below Pascal on
  the same kernel; clock ramp + bursty dispatch are candidate factors). Measure each host.
- The GL 4.6 effective floor excludes some old hardware unless the texture path (GL 3.3) is
  selected.
- The gap from GEMV skeleton to a complete engine (Phase 1) is large.
None fatal; they are the roadmap.
