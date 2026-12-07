# neurotop — neural web display

A bpytop-style live view of the NeuroWare forward pass. The `proc` box is replaced
by a **layered helix**: the transformer's layers are the rungs/nodes (brightness =
real activation norm), bright dots are activation vectors traveling node→node along
the stack (left→right = forward), and the white node marks the layer currently
executing.

**Wired to the real engine.** The C++ forward pass (`core/forward.{h,cpp}`) carries
an optional `Telemetry` hook (zero overhead when off). At each residual-stream update
it emits the real activation norm plus a fixed unit-norm 2D projection of the residual
vector. `core/neurotop_viz.cpp` runs a real greedy generation on a local GGUF and
writes those records to `display/telemetry.json`; `display/serve.py` serves the page
and a `/state` endpoint; `neurotop.html` polls `/state` and renders the helix live.
When no engine is running it falls back to a simulation (badge shows SIM).

## Panels (bpytop grammar)
- `¹device` (green) — compute device + braille activity history, pos/tok/layer/op.
- `²activations` (yellow) — per-layer residual-stream norm meters (real values).
- `⁴neural web` (red, the proc replacement) — layer tree-table, active layer/op,
  vector-direction arrow, heat-colored activity.
- `³vector helix` (magenta) — the layered double helix with traveling dots.

## Helix knobs (in the page)
- **turns** — coil tightness (1–6).
- **dots** — number of traveling activation dots (1–16).
- **motion** — `ride` (continuous along the strand) or `hop` (node→node).

## Run it (on a host with a C++ compiler + the model)
```bash
cd NeuroWare-dev
# 1. build the viz driver
g++ -std=c++17 -O2 -I core core/engine.cpp core/forward.cpp core/neurotop_viz.cpp \
    -o /tmp/nw-neurotop-viz -ldl
# 2. serve the display (http://127.0.0.1:8765)
python3 display/serve.py &
# 3. run a real generation, streaming telemetry (paced so the sweep is visible)
/tmp/nw-neurotop-viz models/qwen2.5-0.5b-instruct-q4_k_m.gguf 60 15000 display/telemetry.json
# 4. open http://127.0.0.1:8765  -> badge flips to LIVE
```
Args: `<model.gguf> [n_gen] [delay_us] [telemetry.json]`. `delay_us` paces each
residual update so the layer sweep is visible (0 = full speed). The forward is
correctness-first (re-runs the sequence each step); incremental KV reuse is a later
speed increment.

## Verified (chassis-main, 2026-11-19)
- Forward correctness preserved with the hook in place: device agreement max_rel
  3.6e-06, argmax MATCH; first 16 generated tokens identical to the llama.cpp oracle.
- Live run on qwen2.5-0.5b (GL compute, RTX 2080 Ti): real residual norms climb
  ~5 → ~75 through the 24 layers; display badge LIVE, helix + panels render cleanly.

Status: **working live prototype** on the engine's own forward pass (no llama.cpp
runtime dependency). Verified live on qwen2.5-0.5b (qwen2, 24 layers) AND tinyllama-1.1B
(llama, 22 layers, GQA 32/4) — generalizes across arch + layer count.

**Known limit (Open item 11):** the forward is DENSE-only. The big local models
(qwen3.6:35b, Nemotron 30B/AEON, LFM2.5-24B, Tiny-Moe) are MoE and won't run until the
forward gains expert routing (top-k gate + per-expert FFN).

Next: MoE forward support, incremental KV reuse for speed, a stdlib-`curses` TUI
version, and vertical-helix orientation.
