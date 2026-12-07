# Correctness fixes (2026-11-15, 2026-11-16)

Six defects that made planner claims unreliable. Each was reproduced before
being changed, and each now has a regression test in
`tests/test_corrections.py`. Suite: **118 tests, OK** (was 100).

## 1. The `-ngl` block range was off by one on the host side

`compute_placement` reported the host-side range as `0-(layers - offload - 1)`.
Ground truth, measured with this box's llama.cpp (`-v`, model LFM3-1.7B, 24
blocks → `n_layer_all + 1 = 25` layer entries, index 0 being the input layer):

| flag | log | device layers |
|---|---|---|
| `-ngl 24` | `offloaded 24/25 layers to GPU` | 1-24 (layer 0 stays on CPU) |
| `-ngl 5` | `offloaded 5/25 layers to GPU` | 20-24 |

llama.cpp uses `i_gpu_start = n_layer_all + 1 - n_gpu_layers`, so the device
range is `(layers+1-offload)..layers` — that part was already right — and the
host range is `0..(layers-offload)`, which was one short. Fixed, and
`format_placement` now says "llama.cpp layers 20-24" so the index space is
explicit (index 0 is the input layer, always host).

## 2. A truncated GGUF crashed the CLI, or worse was silent

Two failure modes, both reproduced on a real file truncated at various offsets:

* cut inside the counts → `ValueError: truncated GGUF` escaped `read_metadata`
  and the CLI died with a traceback (exit 1);
* cut inside the metadata entries → the reader `break`-ed out of its loop and
  returned a profile full of `None`, which the planner then turned into a plan
  claiming "0.00 weights".

`read_metadata` now raises
`truncated GGUF header: read N of M metadata entries`, and the CLI catches it
and prints `error: cannot read <path>: ...` with exit code 2. `plan`, `run`,
`tiers`, `promote` and `bandwidth` all use the same guarded loader.

## 3. `format_bench` printed `None` and `0.0`

Unmeasured paths rendered as the literal string `None`, and the note read
"A copy reached 0.0 GB/s". All metrics now go through a `_num()` helper that
renders absent values as `n/a`, and the "best raw" accumulator starts at `None`
rather than `0.0` so a missing rate is never mistaken for a measured zero.

## 4. `_find_llama()` preferred the Windows binary

It checked `bin/llama-cli.exe` before `bin/llama-cli`, so on Linux a stray
Windows build would win over a native one. The native name is now first on each
platform, with the other as a fallback. `_find_llama` takes an optional `root`
so the preference is testable.

## 5. The Vulkan probe let a software rasteriser win

The Windows path picked `max(devices, key=apiVersion)`. A CPU/virtual device
(llvmpipe, swiftshader, lavapipe) reports the *loader's* version, which is newer
than any hardware driver's, so a software rasteriser was selected as "best".
Device choice is now `_best_vulkan_device()`: real GPUs (device type 1/2) first,
then the highest `apiVersion`, with the software devices only used if there is
nothing else. The Linux probe already had this fix; it is now shared and tested.

## 6. The CUDA probe blamed the hardware for a loader failure

`cuda_functions` treats `llama-cli --list-devices` as the ground truth for CUDA
usability, which is right. But it ran the binary with a bare environment, and a
carried tree ships `libllama.so`/`libggml-cuda.so` **beside the executable** and
**no CUDA runtime at all**. So the loader died on `libllama-cli-impl.so` (then
`libcudart.so.12`) before the binary could report anything — and that was
indistinguishable from "no CUDA device". The probe then fell back to the sm_75
rule and reported:

```
cuda: unusable  [compute-capability heuristic (no llama-cli --list-devices result)]
    NVIDIA TITAN X (Pascal) cc=6.1 ...
    reason: no CUDA device visible to a llama.cpp binary, and compute capability
            6.1 is below the stock sm_75 floor
```

On a machine with **four working GPUs**. Reproduced on `chassis-pascal` (TITAN X
Pascal ×4, driver 550.163.01):

```
$ LD_LIBRARY_PATH=$PWD/bin:/usr/local/lib/ollama/cuda_v12 ./bin/llama-cli --list-devices
  CUDA0..CUDA3: NVIDIA TITAN X (Pascal) (12182 MiB, ...)
```

`_llama_list_devices` now runs the binary twice: first with its own directory on
`LD_LIBRARY_PATH`, then again with the usual CUDA runtime locations
(`/usr/local/cuda*/lib64`, Ollama's bundled `cuda_v*`) added. If neither runs,
`llama_runtime_error()` carries the loader's own message and `cuda_functions`
reports it instead of presenting the sm_75 fallback as a measurement.

After: `cuda: usable [llama-cli --list-devices]` with all four devices listed,
`recommended: cuda`. Note the runtime is found on this box only because Ollama
ships one — the tree itself still does not carry `libcudart`, which is worth
knowing before carrying it somewhere without a runtime.

## Verification

```bash
python3 -m unittest discover -s tests        # 114 tests, OK
python3 -m neuroware plan -m /tmp/trunc.gguf  # error: cannot read ... exit 2
python3 -m neuroware tiers -m models/LFM3-1.7B-Q4_K_M.gguf --json
                                             # layers: gpu_range '1-24'
```
