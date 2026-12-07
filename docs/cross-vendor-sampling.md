# Cross-vendor sampling protocol

How to add a machine to the NeuroWare GPU sample set. Written 2026-11-16.

The point of a large sample is that every record is **comparable**: same tools,
same working set, same warm-up, same fields. An ad-hoc number from a new box is
worth less than no number, because it cannot be placed on the same axis as the
others.

## What we have now

| host | GPU | arch | GL | status |
|---|---|---|---|---|
| debian-host | Quadro GP100 | sm_60 Pascal | 4.6.0 | measured |
| chassis-pascal | TITAN X ×4 | sm_61 Pascal | 4.6.0 | measured |
| chassis-win | Quadro K2200 | sm_50 Maxwell | 4.6.0 | measured (engine); precision pending (host down) |
| M17X R3 | GeForce GTX 670MX | sm_30 Kepler | 4.6.0 | measured |

Four NVIDIA GPUs, three architectures. **No AMD, no Intel, no ARM yet** — that
is the gap this protocol covers.

## The one-command sweep

Copy the tree to the machine, then:

- **Linux**: `sh tools/vendor_sweep.sh`
- **Windows (PowerShell)** `tools\vendor_sweep.ps1`

Each writes a directory `results/sweep-<host>-<UTC date>/` containing:

```
env.txt                     host, OS, CPU, GPU, driver, GL vendor/renderer/version
shader_paths.txt            texture vs compute head-to-head, 268 MB weights
diag_compute_paths.txt      operand-layout attribution (A-F)
precision_paths.txt         fp32 / fp16 / fp8 / int8 / Q4, both paths
bench.json                  engine throughput, if core/ could be built
FAILED.txt                  anything that could not run, with the reason
```

`FAILED.txt` is a first-class output. A machine where the compute path is
absent (GL < 4.3) or where the driver refuses a format is a **useful** record —
it marks a boundary of the sample. Never silently skip.

## Environment requirements, by vendor

The tools need a working OpenGL context and Python 3.13 + `moderngl` + `numpy`.

| vendor / class | GL | notes |
|---|---|---|
| NVIDIA Pascal and newer | 4.6 | everything runs |
| NVIDIA Kepler / Maxwell | 4.6 | everything runs; expect the operand-layout penalty |
| AMD GCN / RDNA / APU | 4.6 | integer textures and R16F are core since GL 3.0; should run |
| Intel Arc / Iris Xe | 4.6 | Windows GL driver is fine; on Linux prefer the native GL driver over Zink |
| ARM (Mali, Adreno, Apple) | GLES 3.1+ or GL via Zink | **the carried `.venv-reference/` is Linux x86-64 only** — an ARM host needs a rebuild from `tools/venv-requirements.txt` |

Two constraints that will bite:

- **The venv is not portable across architectures.** Compiled extensions are
  CPython 3.13 / x86-64. On ARM, `python3.13 -m venv .venv && pip install -r
  tools/venv-requirements.txt` is the rebuild path.
- **Compute paths need GL 4.3.** Texture paths need GL 3.3. A machine below 4.3
  still contributes the texture half — record it and say so.

## What to record, minimum

Beyond the sweep outputs, a record is only useful with:

- **vendor + exact model** (`GL_RENDERER`, not "an AMD card")
- **driver version** — the GTX 670MX is the cautionary case: vendor spec said
  OpenGL 4.1, the installed driver exposed 4.6
- **GL version actually obtained**, and whether it was the highest the driver offers
- **arch level** (compute capability for NVIDIA, GCN/RDNA generation for AMD,
  Xe generation for Intel) — this is what the tables are grouped by
- **whether the engine built and ran**, and if not, the exact refusal

## Gotchas already paid for

- **Warm the GPU before timing.** A cold card reads ~10x low with no error. Both
  benchmark tools warm for ~2 s; keep that in any new tool.
- **Never quote a Pascal number as evidence about pre-Pascal silicon**, and vice
  versa. The operand-layout penalty is 1.05x on Pascal and 5-7x on Kepler/Maxwell.
- **Compare formats by weight GB/s** (`tex GB/s / bytes_per_weight`), not raw
  fetch rate.
- **One GPU per run.** The engine creates a single context; a multi-GPU box is
  not a pool.
- **Driver strings are per-renderer.** A `GL_VERSION` record is evidence for one
  device only.

## Sending results back

Copy the `results/sweep-*/` directory back to the Aurora R4 (the USB stick is the
usual route) and they get folded into `results/shader-paths-*.json`,
`results/precision-paths.json` and the docs' tables.

If a machine cannot run the sweep at all, send `env.txt` — the GL version alone
places it on the coverage axis.
