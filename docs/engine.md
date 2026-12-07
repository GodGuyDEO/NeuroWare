# NeuroWare engine (`core/`)

NeuroWare's own inference engine. It reads a GGUF by itself, keeps its own KV
cache, and runs its own forward pass. It does not link, vendor, or shell out to
llama.cpp — ggml is used only as a *test oracle*, compiled separately and diffed
against.

> **Resuming work?** Read `docs/engine-status.md` first — it has the current
> state, the exact commands to reproduce, the measured baseline on this host,
> and the next increments in order.

```
core/engine.h     Type table, GGUF reader, Device / WeightMatrix interfaces
core/engine.cpp   GGUF parser, dequant_element, CpuDevice, GlDevice, shaders
core/test_core.cpp  fixture writer + device-agreement test (resident and tiled)
core/bench.cpp      throughput: resident vs streamed, machine report, upload calibration
core/ggml_ref.cpp   oracle: links ggml's own ggml-quants.c and diffs dequant
core/ggml_stubs.cpp link stubs so ggml-quants.o links without ggml.c
core/build.sh       build + run the engine test (optionally against a real model)
core/build_ref.sh   build + run the ggml dequant diff
```

C++17, standard library plus `dlopen`. GL and EGL entry points are resolved at
runtime and never linked, so the binary has no GL dependency to satisfy at link
time and can report a clean "no desktop OpenGL" instead of failing to start.

## Status

Done and verified:

- GGUF reader (header, KV, tensor index, data section, both 32- and 64-bit
  length fields).
- Quant kernels for **F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K,
  Q5_K, Q6_K**, on both devices.
- Weight GEMV (`y = W·x`) on both devices, resident and tiled.
- Rowwise ops: **RMSNorm, softmax, SiLU**, on both devices.

Not yet started: attention (the KV cache and the score/softmax/weighted-sum loop),
the MLP wiring, residual adds, and tokenisation. The planner layer
(`neuroware probe` / `tiers` / `dispatch`) is separate and already works.

## Portability

`core/` builds with a C++17 compiler and the standard library. It does **not**
need GL headers: every GL type and constant it uses is declared in
`engine.cpp`, and every entry point is resolved with `dlopen` at run time. A
machine with no GL development package still builds; at run time the GL device
reports why it is unavailable and the CPU device carries on.

`core/bench.cpp` prints the machine it ran on — hostname, CPU model, kernel,
and the GL vendor/renderer/version string — and `--save <file>` writes the same
plus the numbers as JSON. Run it on each host and diff:

```sh
core/build.sh models/qwen2.5-0.5b-instruct-q4_k_m.gguf
g++ -std=c++17 -O2 -I core core/bench.cpp core/engine.cpp -o /tmp/nw-bench -ldl
/tmp/nw-bench models/qwen2.5-0.5b-instruct-q4_k_m.gguf --save results/engine-bench-$(hostname).json
```

## Two devices

| device | what it is | role |
|---|---|---|
| `CpuDevice` | scalar loop, reads the GGUF bytes directly | reference; correct by construction, slow |
| `GlDevice` | GL 4.3+ compute shader over SSBOs | the path that matters on old GPUs |

Both implement the same `Device` interface. A kernel that exists on one but not
the other is a bug, not a feature — `pack_weights` rejects an unsupported type
with a message rather than silently doing nothing.

## Weight packing

Weights are packed **once per tensor** at upload, not per GEMV:

```cpp
auto w = device.pack_weights(type, src, K, N, err);
device.gemv(*w, x, y);
```

`CpuDevice` keeps a pointer to the GGUF bytes and dequantizes on the fly.
`GlDevice` repacks into a 4-byte-aligned uint layout the shader can index, and
stores the packed row length beside the buffer.

Repacked layouts (`uint` = one 32-bit word):

| type | layout | words per 32 or 256 elements |
|---|---|---|
| F32 | native | 32 |
| F16 | native, two halves per word | 16 |
| Q4_0 | `[fp32 d][4 nibble words]` | 5 |
| Q5_0 | `[fp32 d][uint qh][4 nibble words]` | 6 |
| Q8_0 | `[fp32 d][8 int8 words]` | 9 |
| Q4_K | native `[fp16 d\|fp16 dmin][12 scales][128 qs]` | 36 / 256 |
| Q5_K | native `[fp16 d\|fp16 dmin][12 scales][32 qh][128 qs]` | 44 / 256 |
| Q6_K | `[fp32 d][16 scales][128 ql][64 qh]` | 53 / 256 |
| Q4_1 | `[fp32 d][fp32 m][4 nibble words]` | 6 |
| Q5_1 | `[fp32 d][fp32 m][uint qh][4 nibble words]` | 7 |

Notes that cost time to learn:

- **Scales are stored as fp32 bit patterns**, not fp16 bits. The shader reads
  them with `uintBitsToFloat`, which reinterprets rather than converts.
- **Q6_K is repacked because 210 is not a multiple of 4**; the repack is 212
  bytes (1% larger) and makes every field word-indexable. Q4_K (144) and Q5_K
  (176) are already aligned and are copied verbatim.
- **A `uint` index caps a packed buffer at 2 GiB.** `pack_weights` checks
  `words * N` against that and reports instead of wrapping.

## Memory model: residency is a decision, not an assumption

A weight matrix is not assumed to live on the GPU. The engine's placement
decision is expressed through two calls:

```cpp
auto w = device.pack_weights(type, src, K, N, err);   // metadata only
device.prepare_streaming(*w, err);                    // optional: repack once on the host
device.set_resident(*w, r0, r1, err);                 // upload rows [r0, r1)
device.gemv(*w, r0, r1 - r0, x, y);                   // y[r0+i] = W[r0+i] . x
```

- **Hot rows** are made resident once and reused every token.
- **Cold rows** are uploaded a tile at a time and discarded, so device memory
  holds one tile rather than the model.
- `prepare_streaming` repacks the whole matrix on the host **once**. Without it
  the tiled path repacks every token, which measured 0.6 GB/s and cost more
  than the compute it feeds; with it, a tile upload is a pure transfer.

### Measured (Qwen2.5-0.5B, 485 MB of weights, this machine)

| path | s/token | upper bound | bandwidth |
|---|---|---|---|
| `GlDevice`, all weights resident | 0.019 | 51.7 t/s | 23.5 GB/s |
| `GlDevice`, all weights streamed in tiles | 0.130 | 7.7 t/s | 3.7 GB/s |
| `CpuDevice` (scalar reference) | 5.49 | 0.18 t/s | — |

Host→device upload paths, calibrated at 128 MB: `glBufferSubData` 2.0 GB/s,
mapped write 5.8 GB/s, and 6.7 GB/s for back-to-back tiled uploads. The mapped
write is the one `set_fast` uses.

The incumbent on this box (README) is llama.cpp at **8.4 t/s generation** for
this model. Two caveats before reading anything into the comparison:

- The engine numbers are **GEMV-only upper bounds** — norms, softmax, attention
  and sampling are not built. The 8.4 t/s includes all of them.
- The streamed figure **serialises** upload and compute per tile; overlapping
  them would move it toward `max(upload, compute)` instead of the sum.

What the numbers do establish: streaming everything is roughly break-even with
the incumbent, and the hybrid has headroom up to roughly 80% cold rows before it
falls behind — with that fraction shrinking once the missing ops are counted.
That is the design window the planner's tier decision has to aim at.

## The compute shader

Two programs, both 256-lane compute over SSBOs:

- **GEMV** — one workgroup per output row, lanes striding the row, tree
  reduction through shared memory. A `mode` uniform selects the weight layout,
  so one program serves every type.
- **rowwise** — one workgroup per call for RMSNorm, softmax and SiLU, selected
  by a `mode` uniform. Reductions go through the same shared-memory tree.

RMSNorm, softmax and SiLU carry no quant formats, so their oracle is the CPU
scalar loop; the quant kernels are the ones checked against ggml.

## Verification: two independent oracles

A kernel checked only against a reference derived from the same reading of the
format proves nothing. So there are two, and both must pass.

**1. CPU vs ggml** — `core/build_ref.sh <model.gguf> <tensor.name> [rows]`

Compiles ggml's own `ggml-quants.c`, calls its `dequantize_row_*` on real tensor
bytes, and diffs element-by-element against `nw::dequant_element`.

```
$ core/build_ref.sh models/qwen2.5-0.5b-instruct-q4_k_m.gguf blk.0.ffn_down.weight 2
blk.0.ffn_down.weight  type=Q6_K K=4864 N=896 rows=2
  max_abs 0 (at k=-1)   max_rel 0   EXACT
```

Bar: **0 absolute difference.** Measured on this model:

| type | tensor | result |
|---|---|---|
| Q5_0 | `token_embd.weight` (K=896) | EXACT |
| Q8_0 | `output.weight` (K=896) | EXACT |
| Q4_K | `blk.11.ffn_down.weight` (K=4864) | EXACT |
| Q6_K | `blk.0.ffn_down.weight` (K=4864) | EXACT |

**2. GL vs CPU** — `core/build.sh [model.gguf]`

Builds a GGUF fixture with one weight tensor per type, packs and runs each
through both devices, and requires agreement. Passing a real model additionally
packs and runs its K-quant tensors, so those kernels see real quantized bytes
rather than only generated blocks.

```
$ core/build.sh models/qwen2.5-0.5b-instruct-q4_k_m.gguf
fixture: arch=llama block_count=4 data_base=640 tensors=9
  reader: OK (9 tensors)
devices:
  CPU(scalar)  F32    K=512   N=64    resident 0  tiled(16) 0  OK
  ...
  GL(compute)  Q6_K    K=512   N=64    resident 8.58e-05  tiled(16) 8.58e-05  OK
  blk.0.ffn_down.weight
    cpu        Q6_K   K=4864  N=896   resident 0  tiled(224) 0  OK
    gl         Q6_K   K=4864  N=896   resident 5.82e-05  tiled(224) 5.82e-05  OK
ALL OK
```

Each case is checked twice: once with the whole matrix resident, and once in
row tiles with residency replaced as it goes. The tiled column is the path a
model too large for device memory takes, and it must agree with the resident
one exactly — that is what makes the hybrid placement honest.

`core/bench.cpp` then measures the two paths on a real model; see
[Memory model](#memory-model-residency-is-a-decision-not-an-assumption).

Residual differences are float32 accumulation order, not format errors — the
quantized weights are integers, so a layout mistake produces garbage rather than
a small drift.

## Checklist when adding a type

1. Add it to `Type`, `type_name`, `type_block_elems`, `type_block_bytes`.
   Block sizes come from `sizeof(block_*)` in `ggml/src/ggml-common.h`, never
   from `general.file_type`.
2. Implement `dequant_element` for it, transcribed from `ggml-quants.c`.
3. Add a `shader_mode` id, a `packed_row_words` row length, and a repack case.
4. Add the branch to the compute shader, and to `CpuDevice`/`GlDevice` as needed.
5. Add it to the fixture and build. **Do not describe it as working until
   `core/build.sh` and `core/build_ref.sh` have both actually run.**

Two sanity checks catch a wrong type/size table immediately against a real
file: every tensor's `ne0` must be divisible by its block size, and
`data_base + max(offset + nbytes)` must equal the file size exactly.

## Known limits

- Packed weight buffers are limited to 2 GiB (`uint` indices), per resident
  tile and for the host packed copy.
- `prepare_streaming` holds a second, packed copy of the whole tensor in host
  RAM (about 1.05x the quant size). Free the GGUF's own bytes before it if the
  model is large.
- `GlDevice` needs a desktop OpenGL 4.3+ context; without one it reports the
  reason and the CPU device still runs.
- `set_fast` deliberately omits `GL_MAP_UNSYNCHRONIZED_BIT`: with it, a mapped
  write races the previous tile's in-flight compute and the tiled result is
  silently wrong. Correctness first; overlap belongs in the scheduler, not in
  the upload flag.
- Only GEMV exists. There is no forward pass yet, so the engine cannot generate
  a token — it can multiply a matrix by a vector, correctly, on both devices.
