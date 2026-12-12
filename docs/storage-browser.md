# Storage browser — phase 1

`neuroware browse` is a single-model, read-only verdict for a local GGUF
against a recorded Stage 0 storage micro-benchmark. It is deliberately not a
model catalog: no Hugging Face fetch, no index, no filters, and no bench
execution yet. The purpose is to make the storage tier's measured numbers
consumable by the planner without pretending they are a measured batched
inference path.

## Command

```bash
python -m neuroware browse \
  -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --storage-bench ../runs/storage_bench/20261212/summary.json
```

Add `--json` for machine-readable output or `--out report.json` to write the
JSON while keeping the table on stdout. `--ctx` and `--cache-type` only shape
the resident/host plan; the storage verdict is independent of context.

## Inputs

- **Model**: a local GGUF. Metadata is read with the existing `gguf` reader
  (architecture, file type, size, layers, tensor count, context, KV heads).
- **Storage bench**: a Stage 0 `summary.json` with schema
  `nw-storage-stage0-final/1`. The browser uses the best cold real-data cell,
  its per-drive breakdown, the sequential ceiling and warm page-cache references,
  the breakeven table, the baseline tok/s/batch, and the fingerprint.
- **Optional `--verify-model`**: SHA-256 the model and compare it with the
  fingerprint's source/Optane hashes. Without it, a path that differs but has
  the same size and tensor count is treated as a match with a warning.

If the model does not match the bench model, the browser does not apply the
bench's baseline to it. It reports `model_mismatch` and says to run Stage 0 for
this model.

## Verdict logic

Let `W` be the bench model's tensor bytes, `B` its cold sequential read bandwidth
in bytes/s, `T` the measured baseline tok/s, and `N` the baseline batch. The
bandwidth needed to match the baseline at its own batch is:

```
required_baseline = W * T / N
```

The bandwidth needed to match that tok/s at batch 1 is:

```
required_batch1 = W * T
```

The storage estimate at batch 1 is `W` bytes per token, so:

```
storage_tok_s_batch1 = B / W
breakeven_batch = T * W / B
```

The verdict codes:

| code | label | condition |
|---|---|---|
| `not_viable_batch1` | `NOT VIABLE AT BATCH 1` | `B < required_batch1` |
| `theoretical_only` | `THEORETICAL ONLY — NOT MEASURED` | `B >= required_batch1`, but no measured batched path |
| `measured_viable` | `MEASURED VIABLE (BATCHED PATH)` | a recorded batched path measured `>= T` |
| `model_mismatch` | `NO MEASURED BASELINE FOR THIS MODEL` | model does not match the bench |
| `no_storage_measurement` | `NO STORAGE MEASUREMENT` | no usable cold real result |
| `no_measured_baseline` | `NO MEASURED BASELINE` | baseline missing/invalid |

`theoretical_only` can still have a pre-registered pass when `B` clears
`T * margin`; that is a theoretical clearing point, not proof. The
`breakeven_batch` is the batch at which linear batching would clear the locked
baseline. It is an integer-independent planning number; the integer is reported
separately.

Unless a real batched path is recorded and measured at or above the baseline,
the verdict keeps `measured_option: "resident/host"` and sets
`real_batched_path_measured: false`. A bandwidth number is never promoted to a
measured batched result. The JSON carries both bandwidth requirements
(`required_bw_for_baseline_gbs` and `required_bw_for_batch1_gbs`), the derived
breakeven batch, and the fingerprint (inline plus its file path).

## First recorded example

For the 0.5B Q4_K_M on the Xeon box:

- locked/best resident path: **75.0 tok/s**, batch 1 (CUDA sm_75, 64-token greedy)
- best cold storage cell: **P510 direct, jobs 8**, **2.862 GB/s** logical
- storage estimate at batch 1: **5.90 tok/s**
- required for 75 tok/s: **36.409 GB/s** at batch 1 (43.691 GB/s at the 1.2x pre-registered margin)
- theoretical linear-batching breakeven: **batch 12.72** (integer **13**)
- verdict: **NOT VIABLE AT BATCH 1**; storage is `theoretical_not_proven`;
  resident/host is the only measured option.

The reason and supporting numbers are in the JSON; the table prints the same
fields plus the resident/host plan from the existing probe → tiers → plan
pipeline.

## Recorded artifact

The 0.5B report used for this section is regenerable with the command above
and is stored at:

- Stage 0 run: `../../runs/storage_bench/20261212/summary.json`
- Fingerprint: `../../runs/storage_bench/20261212/fingerprint.json`
- Browser report: `../../runs/storage_bench/20261212/browser-05b.json`

The report is a generated artifact, not a checked-in model or benchmark input.

## What is deliberately not claimed

- Not a promise that storage can serve inference.
- Not a measured batched path.
- Not a replacement for a real decode run with prefetch/double-buffering.
- The resident/host plan's predicted tok/s is an upper bound and may be
  unavailable when tier bandwidth was not measured; it is not a measurement.

The only way to move from `theoretical_only` to `measured_viable` is a real
batched storage path measured in the decode loop, with the measured tok/s and
batch recorded in the bench schema.

## Deferred phase 2

HF/local model listing, search by size/arch/quant/license, RAM+VRAM+storage
headroom filters, supported-quant and backend filters, max-context/KV estimates,
and a one-click plan/bench action. Those consume the same probe → tiers → plan
pipeline and the storage schema; they should not be built until the tier numbers
and this verdict logic are stable.

## Tests

`tests/test_browser.py` covers the decline, the theoretical-only case, the
measured-batched escape hatch, model mismatch, the no-stream-promise output,
schema rejection, and the recorded 0.5B example.