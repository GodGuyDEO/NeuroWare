# The handoff cost — the number that decides feasibility

The project's premise requires splitting a model across two processors: GPU for
the matmul, CPU for everything else (attention, softmax, layernorm, residual).
On hardware with no CUDA and no Vulkan there is no way around this. So the real
budget is not bandwidth — it is **how many times per layer the pipeline must
drain to the host**.

Measured on the GP100 (moderngl, OpenGL):

| operation | time | note |
|---|---|---|
| render + `finish()` | 0.248 ms | device work only |
| render + `finish()` + **readback** (`texture.read()`) | **12.02 ms** | forces full drain + PCIe transfer |
| 20 renders, one sync at the end | 4.72 ms total (0.237 ms each) | amortised submission |
| idle `finish()` | 2.2 µs | the barrier itself is cheap |

**Readback costs 48× the render.** The barrier (`finish`) is nearly free at
2.2 µs; what kills you is pulling device memory back across PCIe after a drain.
At 12 ms for 64 MB that is 5.6 GB/s effective — slower than the disk tier.

## What this means per token

A transformer layer needs, at minimum:
1. matmul(s) on device
2. a reduction result back on host (or a device-side reduce)
3. normalisation, attention score work, softmax on host
4. feed-forward matmul on device
5. repeat × N layers

If steps 2-3 require a device→host readback per layer, then at 12 ms each:

```
16 layers × 2 readbacks × 12 ms = 384 ms/token  ->  2.6 tok/s
```

Against a CPU-only baseline of ~26 t/s for OLMoE on this box, that is a
**10× regression**. The texture path would be catastrophically worse than doing
everything on the CPU.

The measured amortised pattern is the way out: submit many device ops before
syncing once (0.237 ms/op vs 12 ms when each op drains). 16 layers × 2 ops with
a single drain = 8.8 ms, which is fine. **So the design constraint is: never
let the host see intermediate values within a layer.**

## Design consequences

| rule | why |
|---|---|
| Keep the entire per-layer computation on device | one readback per *token*, not per layer |
| Do the final softmax/normalisation on device too | otherwise attention forces a mid-layer drain |
| Accumulate partial sums on device | MRT write 439 GB/s is cheap; readback is not |
| Batch independent work into one submission | 0.237 ms/op amortised vs 12 ms per drain |
| Avoid any `texture.read()` in the hot loop | 48× penalty, measured |

This also rules out a naive "GPU does GEMV, CPU does the rest" split. That
architecture cannot work on PCIe-attached hardware — not on Kepler, not on
anything. It only works if the non-matmul ops also have a device implementation,
which means writing kernels for them, which means the engine needs to be a real
backend rather than a matmul offload shim.

## Revised viability statement

The texture path is viable **only as a full backend** that keeps a whole layer's
work resident on device:

```
viable:   [device: gemm + norm + attention + softmax] -> readback -> next token
not viable: [device: gemm] -> readback -> [CPU: norm+attn] -> [device: gemm] -> ...
```

The second form is what a "planner that offloads some layers" naturally
produces, and on this measurement it loses to CPU-only by an order of magnitude.

The 0.28 add/byte hierarchical-reduction problem from
`blit-as-process-chain.md` and this handoff problem are the same problem in two
guises: **minimise the number of times data crosses a boundary.**

Files: `results/handoff-cost.txt`.
