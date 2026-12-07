# Running the shader/texture benchmarks on Windows

For the GTX 670MX machine (`GodGuy@192.0.2.40`, Windows 10 Pro 19045). Written
2026-11-16.

## Why the carried environment does not work here

`.venv-reference/` on the stick is a **Linux** environment. Its compiled
extensions are `glcontext/egl.cpython-313-x86_64-linux-gnu.so` and
`glcontext/x11.cpython-313-x86_64-linux-gnu.so` — EGL and X11 backends. Windows
needs the `win_amd64` wheels instead, so the carried venv is dead weight here and
`tools/venv-reference.sh` cannot repair it (it retargets paths, not platforms).

So Windows builds its own small environment. Nothing else is required: no MSVC,
no mingw, no OpenCL SDK.

## Install

1. **Copy the tree to a local disk.** Removable media is slow and gets
   permission-games:
   ```
   xcopy /E /I /Q D:\NeuroWare-dev C:\NeuroWare-dev
   ```
   (or copy in Explorer). Then work in `C:\NeuroWare-dev`.

2. **Install Python 3.13 (64-bit)** from <https://www.python.org/downloads/>.
   Any 3.13.x works; the wheels below are `cp313-win_amd64`. Tick *Add python.exe
   to PATH* during setup.

3. **Create the environment** (in PowerShell or cmd, from the tree):
   ```
   py -3.13 -m venv .venv
   .venv\Scripts\python -m pip install --upgrade pip
   .venv\Scripts\python -m pip install moderngl==5.13.0 numpy==2.5.4
   ```
   `pyopencl` is deliberately **not** installed: `shader_paths.py` treats it as
   optional, and on Windows it needs an OpenCL SDK that this machine does not
   have. The OpenCL row will report FAILED, which is the honest answer.

   Both pinned versions have `cp313-win_amd64` wheels (checked against PyPI), and
   `glcontext==3.1.0` — moderngl's backend — ships one too.

## Run

```
.venv\Scripts\python tools\shader_paths.py
.venv\Scripts\python -m neuroware bench --json
.venv\Scripts\python tools\verify_compute.py
```

`shader_paths.py` is the head-to-head you want: fragment `R32UI` (texture),
fragment `RGBA32UI` (texture, 4 streams), GL compute shader (SSBO), and OpenCL.
Same 268 MB weight traffic as the GP100 and TITAN X runs, so the numbers are
directly comparable — see `shader-paths.md`.

`neuroware bench` adds the texture fetch and Q4 GEMV paths plus the host-RAM
baseline, and `verify_compute.py` checks the compute kernel against a NumPy
reference.

### Expect GL 4.6.0

`tools/glprobe-win.ps1` already measured this machine at **OpenGL 4.6.0 NVIDIA
418.96** with `GL_ARB_compute_shader` present, so `require=460` will succeed and
the compute-shader path is available.

### Warm-up is built in

Both tools now warm the device for ~2 s before timing. Without that a cold GPU
reads ~10× low (measured: 18.1 GB/s cold vs 264.6 GB/s warm on a TITAN X). If you
are comparing against numbers taken before this fix, prefer the newer ones.

## Not covered

* **The engine (`core/`) does not build here.** `core/build_win.bat` needs the MSVC
  C++ workload; this machine has no compiler at all. Building it means installing
  the VC++ build tools (as was done on chassis-win) or cross-compiling from Linux.
* **`neuroware functions`** works (stdlib only) but its `opengl` probe uses
  `linux_probe.py`, which is Linux-specific — expect that one path to be absent.

## Compare

| path | GP100 (sm_60) | TITAN X (sm_61) | GTX 670MX (sm_30) |
|---|---|---|---|
| fragment `R32UI` | 115.0 | 159.6 | *run it* |
| fragment `RGBA32UI` | 128.4 | 179.6 | *run it* |
| GL compute SSBO | 127.2 | 157.6 | *run it* |
| OpenCL | 64.0 | n/a | n/a |
