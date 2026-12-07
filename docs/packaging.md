# Packaging

NeuroWare ships as a single self-contained Windows executable, so it can be
carried to a machine and run without installing Python or anything else.

## Build

```bash
pack/build.sh          # writes dist/NeuroWare.exe
```

PyInstaller needs no C compiler, which matters here: the project machine has no
MSVC, CMake or Ninja, and this still builds.

## Verified

| | |
|---|---|
| Size | 49.6 MB, single file |
| Startup | ~4.8 s (`--onefile` extracts to a temp directory on every run) |
| Commands | probe, plan, bench, promote, bandwidth, tiers, run |
| Bundled | interpreter, `neuroware`, numpy, onnxruntime-directml, pyopencl, moderngl |

**Self-containment was tested, not assumed.** The executable was run from a
different working directory, and then again with the project's `.venv` renamed
away - every path still measured, including DirectML. It is not picking up the
build machine's environment.

## Caveats

- **The accelerator paths still need the target's drivers.** DirectML ships
  with Windows 10+; OpenCL and OpenGL come from the GPU vendor. The exe carries
  the *clients*, not the drivers. A machine with no usable driver reports those
  paths absent, which is the intended behaviour.
- **Startup cost.** `--onefile` extracts on each launch. A `--onedir` build
  starts faster but is a folder rather than one file.
- **Antivirus.** PyInstaller bootloaders are a common false-positive target.
  If the exe is flagged, that is the packer, not the code - but it is worth
  knowing before handing the file to someone.
- **Models are not bundled.** They are separate files by design; `plan` and
  `tiers` take a path, `bench` does not need one.
- **Rebuild after code changes.** The exe is a snapshot; `pack/build.sh` makes
  that a one-command step.

## Not verified

Cross-machine runs. The exe has only been executed on the build machine, so
"runs on an arbitrary Windows box" is a reasonable expectation rather than a
tested claim - which is exactly what `bench` on the target machine would
establish.
