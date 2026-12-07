# The capability module (`neuroware.functions/1`)

Built 2026-11-15 in the Linux test copy (`~/neuroware-test`), on the GP100 box.

## What it is

`probe` answers *what hardware is present*. The capability module answers the
question an adaptive engine actually needs: **which compute functions can this
machine drive?**

That is a different question, and conflating the two is what makes capability
tables lie:

| hardware present | functions actually available |
|---|---|
| Quadro GP100, cc 6.0 | Vulkan `shaderFloat16`, `shaderInt8`, 8/16-bit storage |
| same card, OpenCL driver | `cl_khr_fp64`, int64 atomics, image writes — **no** `cl_khr_fp16` |
| same card, GL 4.6 | integer textures, bit ops, fp64 shaders, compute shaders |

So the module reads the driver's own reported surface. Nothing is inferred from a
model name except where the code says so explicitly.

## Where it lives

```
neuroware/functions.py     the module: per-path detection + path ranking
neuroware/linux_probe.py   Vulkan extensions/features2 and EGL/OpenGL sensing
neuroware/dispatch.py      _pick_backend() now consumes the report
neuroware/cli.py           `neuroware functions` subcommand; plan/run pass the report
tests/test_functions.py    synthetic-profile tests + a host smoke test
```

Stdlib only. No third-party packages.

## Output

```
neuroware functions            # human readable
neuroware functions --json     # neuroware.functions/1
neuroware functions --out functions.json
```

Top-level keys: `cpu`, `cuda`, `vulkan`, `opencl`, `opengl`, `paths`,
`recommended`, `notes`.

`paths` is every path with a `usable` flag, in preference order
(`cuda, vulkan, opencl, opengl, cpu`). `recommended` is the first usable one.
`plan` embeds a compact `path_ranking` and prints it.

## Detection rules, and why

**Probe the runtime, not the spec sheet.** `cuda.usable` is decided by running
`llama-cli --list-devices` and looking for `CUDA<n>:` lines. On this box that
reports two GP100s, while the static rule ("cc 6.0 < sm_75 floor") says the card
is unusable. The floor is a build default, not a hardware property; a llama.cpp
built for the arch runs it. Only the binary knows which binary you have.

When no runtime is present, the module falls back to the compute-capability
heuristic and says so in `source` and `reason`.

**Vulkan features: the extension string wins.** Measured on this host
(NVIDIA 555.58.02, Vulkan 1.3.278):

* `vkGetPhysicalDeviceFeatures2` with a 1.0 instance fills **nothing**.
* With a 1.2 instance it fills `VkPhysicalDeviceVulkan11Features`
  (`storageBuffer16BitAccess = true`) but leaves `VkPhysicalDeviceVulkan12Features`
  (`shaderFloat16`, `shaderInt8`, `storageBuffer8BitAccess`) **zeroed**.
* `vulkaninfo` on the same device reports all four as `true`.
* The device extension string (`VK_KHR_shader_float16_int8`, `VK_KHR_16bit_storage`,
  `VK_KHR_8bit_storage`) reproduces `vulkaninfo` exactly.

So `vulkan_functions()` resolves each feature from extensions first, uses
features2 as corroboration, and records a disagreement in `notes` when they
differ. Every per-device entry carries `feature_source` so the reader can see
which route produced each bit.

Evidence: `results/vk-chain-fix.txt`, `results/vk-extensions-correct.txt`,
`results/vk12-features-fixed.txt`, `results/vk-sType-bruteforce.txt`.

**OpenGL is the floor, and it is probeable without a context library.** GL needs
a current context to answer `glGetString`. `linux_probe.opengl_info_linux()`
creates a surfaceless EGL context with ctypes:

1. `eglGetDisplay(EGL_DEFAULT_DISPLAY)` + `eglInitialize`
2. **`eglBindAPI(EGL_OPENGL_API)`** — without this the driver hands back an
   *OpenGL ES 1.1* context (measured), which is a completely different function set
3. `eglChooseConfig` with `EGL_RENDERABLE_TYPE = EGL_OPENGL_BIT`, then
   `eglCreateContext` + `eglMakeCurrent` with no surface

That yields a real 4.6 desktop context on this headless box. Capabilities are
derived from the GL version (integer textures core since 3.0, bit ops since 3.3,
fp64 since 4.0) **or** the extension string — because in a 4.x context those ARB
extensions are core and are absent from `GL_EXTENSIONS`. Checking the extension
string alone would report the path as unavailable on exactly the hardware that
supports it best.

A renderer matching `llvmpipe|softpipe|swiftshader|lavapipe|software` is flagged
`software_renderer` and marked unusable as an accelerator.

**OpenCL: report what the device says, including the absence.** This driver
exposes `cl_khr_fp64` but not `cl_khr_fp16`. A decision made from Vulkan alone
would miss the fp16 path; a decision made from OpenCL alone would miss it too.
Both are reported side by side.

## Integration

`_pick_backend(gpu, functions=None)`:

* with a report — use `recommended.path` and the report's usable list;
* without — the legacy static order (CUDA > Vulkan > CPU), documented as a guess.

`plan(..., functions=...)` adds `path_ranking` (`recommended`, `usable`, `notes`)
and prints `paths : ... (recommended: ...)`. The CLI computes the report once from
the profile it already has, so `plan`/`run` cost one extra capability pass.

## Test status

`100 tests, OK` — 87 pre-existing plus 13 new in `tests/test_functions.py`
(deterministic synthetic profiles; the host smoke test is skipped on Windows).

## Honest gaps

* **Windows GL probing is not implemented** — it needs a windowed context, and
  `opengl_functions()` returns a reason rather than a guess.
* **Vulkan features2 is unreliable here** (above); extension inference is used,
  so a device whose extensions are hidden but whose features are set would be
  under-reported.
* **Precision for CUDA is inferred from compute capability**, labelled
  `inferred-compute-capability`. Usability is measured; precision is not.
* **No power or PCIe-link probe yet.** Both dominate the plan on a mobile or
  thermally limited machine; see `docs/target-gtx675mx.md`.
