# Exotic accelerators: what old silicon can and cannot do

NeuroWare targets hardware the mainstream runtimes ignore. That includes old
GPUs, integrated graphics, NPUs, FPGAs - and, in principle, cryptocurrency
mining ASICs. This note records the engineering boundary so the question does
not have to be re-litigated each time.

## The capability of a Bitcoin mining ASIC

A SHA-256 mining ASIC is a fixed-function pipeline. It accepts an 80-byte
block header from the host and searches the 32-bit nonce for a value where

```
SHA256(SHA256(header || nonce)) < target
```

returning the nonce, or "no solution". That is the entire instruction set. It
cannot compute `SHA256(arbitrary_input)`: the framing, the double hash and the
search loop are all hard-wired. This is confirmed by the bitcoin.stackexchange
consensus answer ("Bitcoin mining ASICs can't compute SHA-256 of an arbitrary
input at all") and by the HASHER project's own README, which records the same
finding from the hardware side.

## Why "translate inference into mining math" does not work

Mining is a **preimage search**. Inference is a **function evaluation**.

To express a model as a mining problem you must write it as a predicate on a
hash: "find nonce *n* such that *P(H(header || n))*". But *P* is the model, so
evaluating *P* requires running the model. The work does not move to the ASIC;
it stays on the host. You can only convert evaluation into search if you
already know the answer and are merely recognising it - which is circular.

Concretely, for `y = Wx`:

- search for `n` with `H(header || n) = y` - but `y` is what you want;
- search for `n` whose hash "looks like" the right `y` - but "looks like" is
  defined by the model you are trying to avoid running.

Either way the ASIC contributes only the candidate `n`, and the candidate is
worthless until the host evaluates it.

## The one legitimate technique: random features

A hash output is a pseudo-random bitstring, so `H(header || i)` for varying `i`
is a random projection of the input - Locality-Sensitive Hashing, or a random
feature map. A classifier can then be approximated as

```
y ~ sum_i w_i * phi_i(x)
```

This is real, and it is what HASHER does. But note where the arithmetic lands:
the ASIC supplies the random features `phi`; the weighted sum - the actual
inference - runs on the host. The ASIC is a feature generator, not a compute
engine, and a SHA-256-derived random projection is a worse feature map than the
matmul it replaces.

HASHER's own numbers confirm the bottleneck is not the silicon: the nonce
search completes in nanoseconds and the end-to-end latency is dominated by a
network call.

## What mining ASICs are actually useful for

| Capability | Honest use |
|---|---|
| Preimage search over 2^32 nonces | brute-force candidate generation |
| Pseudo-random bitstrings | verifiable randomness, sampling |
| Verifiable work | consensus, ticket/lottery schemes |

None of these is "run the model". They are the *generate* half of a
generate-and-test loop, and inference has no test half that can be pushed onto
a hash.

## Where the instinct does work: FPGA

"Use the hardware's natural state instead of reprogramming it" is a sound
principle - it is why GPU inference uses tensor cores and why ASICs are
unbeatable at hashing. It fails for SHA ASICs only because their natural state
is *search*, and search cannot evaluate a function.

FPGA mining boards are reprogrammable. A soft-core plus a systolic matmul
pipeline can be flashed onto old Spartan/Virtex hardware and run real
inference. That is the version of "repurpose mining silicon for AI" with a
working path, and it is the right target for `neuroware-exotic`.

## Useful proof of work

A separate, real research area changes the *consensus* rather than the
silicon: miners perform useful work (matrix products, inference queries) and
the chain settles on that. See PoML, Pearl and Vearl. The empirical caveat
matters: a published measurement of Pearl's deployed network found it produced
zero useful AI computation - the "usefulness gap" between what a protocol
verifies and what is useful is still unsolved.

## References

- bitcoin.stackexchange: "How specific are ASIC's design? Can they single hash
  SHA256?" - ASICs cannot hash arbitrary input.
- HASHER (github.com/guiperry/HASHER) - SHA-256 ASIC as an LSH bucket
  generator; documents the "hard-wired for the Bitcoin mining loop" pivot.
- FlexGen (arxiv 2303.06865) - aggregate GPU/CPU/disk memory for inference.
- PowerInfer (arxiv 2312.12456) - neuron-aware CPU/GPU hybrid inference.
- Proof-of-ML-Inference (arxiv 2610.26713) and "The Usefulness Gap in
  Proof-of-Useful-Work" (arxiv 2606.04819).
