# The reference `.venv`

A known-good Python environment, carried on the stick so a new machine can run
the accelerator probes without a network install. It lives at

```
/mnt/usb/NeuroWare-dev/.venv-reference/
```

Read this before copying it anywhere — a venv is **not** relocatable by default,
and copying one naively is the single easiest way to waste an afternoon.

## What is in it

CPython **3.13.5**, x86-64, with the packages the probe/bench code uses:

| package | version | why |
|---|---|---|
| numpy | 2.5.4 | array maths for every probe |
| moderngl | 5.13.0 | OpenGL compute/texture path |
| glcontext | 3.1.0 | moderngl backend loading |
| pyopencl | 2026.1.5 | OpenCL path |
| pytools | 2026.1.1 | pyopencl support |
| siphash24 | 1.9 | pyopencl dependency |
| onnx | 1.23.2 | DirectML/ONNX path |
| protobuf | 7.36.2 | onnx dependency |
| ml_dtypes | 0.6.0 | onnx dependency |
| platformdirs | 4.14.5 | onnx dependency |
| typing_extensions | 4.16.0 | dependency |
| pip | 25.1.1 | so the venv can repair itself |

**You do not need this for the planning layer.** `neuroware/` is standard
library only, and `core/` is C++17 with no third-party dependencies. Plain
`python3 -m unittest discover -s tests` works with a bare interpreter. The venv
exists for the paths that talk to real accelerators.

## Why a verbatim copy breaks

Three things in a venv record **absolute paths**, and a fourth is a hard
platform tie:

1. **`bin/python3` is an absolute symlink** to the interpreter it was built
   with (`/bin/python3` here). On another machine that path may not exist.
2. **Every script in `bin/` carries a baked shebang**, e.g.
   `#!~/neuroware-test/.venv/bin/python3`.
3. **`pyvenv.cfg`** records `home`, `version`, `executable` and the
   `command` that created it — all pointing at the original location.
4. **The compiled extensions are tied to CPython 3.13 and x86-64**
   (`numpy/*.cpython-313-x86_64-linux-gnu.so`, `siphash24…so`,
   `moderngl/mgl…so`). A different minor version or architecture needs a
   rebuild, not a copy.

Plus one property of the **stick**: exFAT cannot store symlinks at all, so a
copy made on the stick is missing `bin/python*` and `lib64` entirely. That is
expected and is repaired by the script below.

## Using it on a new machine

```sh
# 1. copy it off the stick to a real filesystem (the stick is only the carrier)
cp -R /mnt/usb/NeuroWare-dev/.venv-reference ~/NeuroWare-dev/.venv-reference

# 2. repair it: retargets bin/python*, rewrites the shebangs and pyvenv.cfg,
#    recreates lib64, then proves the result by importing the packages
sh ~/NeuroWare-dev/tools/venv-reference.sh ~/NeuroWare-dev/.venv-reference

# 3. use it
cd ~/NeuroWare-dev
.venv-reference/bin/python -m unittest discover -s tests -q
```

Pass the interpreter explicitly if `python3.13` is not on `PATH`:

```sh
sh tools/venv-reference.sh ~/NeuroWare-dev/.venv-reference /usr/bin/python3.13
```

`tools/venv-reference.sh` is idempotent — run it again any time the tree moves.

### If the target is not CPython 3.13 / x86-64

The copy will import-fail on the compiled packages. Two options:

- **Same minor version, different path** → the script fixes it.
- **Different minor version or architecture** → rebuild instead:

  ```sh
  python3 -m venv .venv && .venv/bin/pip install -r tools/venv-requirements.txt
  ```

  That needs network. If the target has none, do the install on a machine that
  does and carry the resulting `.venv` the same way.

## Verifying a carried copy

```sh
.venv-reference/bin/python - <<'PY'
import sys
print(sys.version)
import numpy, moderngl, glcontext, pyopencl, onnx
print("numpy", numpy.__version__)
PY
```

If that prints, the venv is good. If it fails on the `.so` files, the
interpreter or architecture differs — see above.

## Notes

- **Do not** use the reference copy as a live development venv on the original
  machine. Keep it read-only-ish and build a fresh `.venv` for real work.
- The venv is ~121 MB. Copying to the stick takes on the order of a minute
  (USB 2.0, ~10 MB/s).
- The stick's `README-USB.md` covers the exFAT quirks: write with `sudo`, no
  `chmod`/`chown`, unmount before unplugging.
