# Test-bed system layout — 2026-11-15

Recorded on the machine the NeuroWare copy was exercised on. This is a *test*,
not the project's shipped docs: the project's own `docs/hardware-findings.md`
describes a different (Windows) test bed.

## Machine

| | |
|---|---|
| OS | Parrot Security 7.4 (Debian 13), kernel 7.1.13+parrot7-amd64, x86_64 |
| CPU | Intel Core i7-4820K @ 3.70 GHz — 4 cores / 8 threads, Ivy Bridge-EP |
| CPU flags | `sse4_2`, `avx` present; **no** `avx2`, **no** `fma` |
| RAM | 31.26 GB total, ~26 GB available |
| GPU 0 | Quadro GP100 (GP100GL, deviceID 0x15f0), sm_60, 16384 MiB, PCI 01:00.0 |
| GPU 1 | Quadro GP100, sm_60, 16384 MiB, PCI 02:00.0 |
| Driver | NVIDIA 555.58.02 |
| Vulkan | instance 1.4.309; GPUs report apiVersion 1.3.278 (+ llvmpipe 1.4.354) |
| OpenCL | 1 platform "NVIDIA CUDA", OpenCL 3.0 CUDA 12.5.85, 2 devices, 56 CU each, 15.89 GB each |

## Storage layout

| Mount | Device | FS | Size | Used | Avail |
|---|---|---|---|---|---|
| `/` | /dev/sdb1 (`ssd`) | btrfs | 932 G | 138 G | 794 G |
| `/mnt/project1` | /dev/sdc | btrfs | 1.9 T | 20 G | 1.8 T |
| `/mnt/project2` | /dev/sda | btrfs | 1.9 T | 74 G | 1.8 T |
| `/mnt/project3` | /dev/sdd | btrfs | 1.9 T | 2.0 G | 1.9 T |

Source tree lives on `/mnt/project2` (spinning disk). The test copy was placed
on the root SSD at **`~/neuroware-test`** so the disk tier is not
measured against the same physical platter that holds the models.

## Test copy construction

```
cp -a neuroware tests docs README.md LICENSE pyproject.toml pack .gitignore \
      ~/neuroware-test/
mkdir -p models bin
ln -s /mnt/project2/NeuroWare/models/*.gguf models/      # 4 models, symlinked
ln -s ~/llm/llama.cpp/build/bin/llama-cli  bin/llama-cli
ln -s ~/llm/llama.cpp/build/bin/llama-bench bin/llama-bench
python3 -m venv .venv
.venv/bin/pip install pyopencl moderngl onnx
```

The vendored `bin/` in the source tree is Windows-only (PE `.exe` + `.dll`), so
`bin/llama-cli` here points at the box's own llama.cpp build instead.

## llama.cpp build used as the callee

| | |
|---|---|
| Path | `~/llm/llama.cpp/build/bin/llama-cli` |
| Version | 0.9.0-dev, build 1, commit `5676dfb` |
| Build type | Release, GGML_CUDA=ON |
| CUDA devices seen | 2 × Quadro GP100, cc 6.0, VMM yes, 16266/16267 MiB |
| Free VRAM at rest | CUDA0 10208 MiB, CUDA1 1287 MiB |

Note this build is **newer** than the one the project documents (`b12383`,
commit `c56be86`). It has working CUDA for sm_60.
