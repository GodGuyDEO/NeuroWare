# Pascal 4-way SLI on chassis-pascal — parked note

**Status: parked.** Recorded 2026-11-16 so it can be picked up later without
re-deriving the research. Nothing here is a plan of action yet.

**Question:** chassis-pascal has four TITAN X (Pascal) cards and a physical 4-way SLI
bridge. Can that be made to work, and would it matter for NeuroWare?

**Short answer:** the bridge is the wrong generation, NVIDIA only ever wired
3-/4-way Pascal SLI up for benchmarks, and the installed driver has no SLI at
all. Even fully working, SLI is a frame-*rendering* technology and would not
accelerate NeuroWare's OpenGL compute. Details and open questions below.

---

## The machine

| | |
|---|---|
| host | `chassis-pascal` (192.0.2.20), Parrot Security 7.4, kernel 7.0.13 |
| CPU | Intel i7-4820K (4c/8t) |
| RAM | 62 GB |
| GPU | 4× NVIDIA TITAN X (Pascal, GP102), 12 GB each |
| driver | **550.163.01** (built 2025-04-08) |
| bridge | **ASUS ROG 4W SLI BRIDGE ENTHUSIAST REV. 1.00** (fitted, per owner) |

## What we measured

Read-only checks on the box:

```
$ nvidia-smi -q | grep -c SLI
0
$ nvidia-smi -q | grep -A2 "Bridge Chip" | grep -E "Type|Firmware" | sort | uniq -c
      4   Firmware  : N/A
      4   Type      : N/A
$ nvidia-smi topo -m
        GPU0  GPU1  GPU2  GPU3
GPU0     X    PHB    PHB    PHB
GPU1    PHB     X    PHB    PHB
GPU2    PHB    PHB     X    PHB
GPU3    PHB    PHB    PHB     X
$ DISPLAY=:0 nvidia-settings -q all | grep -iE "attribute.*(sli|bridge|nvlink)"
  Attribute 'GPUSLIBridgeLogoBrightness'
  Attribute 'SliMosaicModeAvailable'      # = 0 on all four GPUs
```

Interpretation: **no SLI is enabled**, and more strongly the driver exposes no
SLI control surface at all — no `Sli`/`SliMode` attribute, no `nvidia-smi` SLI
section or commands, no `/etc/X11` reference. `Bridge Chip: N/A` is the driver
declining to enumerate the bridge, **not** evidence that none is fitted; the
owner confirms the ROG bridge is installed.

Incidentals worth recording:

- `SliMosaicModeAvailable` is *mosaic/surround*, not SLI; `GPUSLIBridgeLogoBrightness`
  is cosmetic bridge-LED brightness. Neither implies a working SLI link.
- `pcie.link.gen.current` reports **Gen 3** for GPU0/1 and **Gen 1** for GPU2/3.
  Often just idle downshift, but worth confirming before any multi-GPU streaming
  design — see "Open questions".

## The bridge is a Maxwell-generation part

The ROG Enthusiast SLI Bridge shipped in 2015 for GTX 900/700/600. ASUS's own
compatibility list for it covers MATRIX/POSEIDON/STRIX GTX 980, GTX 970, 960,
780, 770, 760, 680, 670, 660, 650 TiB — **no GTX 10-series and no TITAN X**.
Source: <https://www.asus.com/content/compatible-model/>

Pascal changed the SLI topology. GTX 10xx / TITAN X route **both** SLI fingers
through a new **SLI HB** bridge running at 650 MHz (vs 400 MHz on the previous
generation), and that is inherently a **2-way** link. TechPowerUp: *"Traditional
triple- and quad-SLI setups are gone as well."*
<https://www.techpowerup.com/review/nvidia-titan-x-pascal/4.html>

A classic 4-way bridge is one finger per adjacent pair — the pre-Pascal shape.
Whether the ROG 4-way physically seats on TITAN X cards is **unverified**; the
electrical generation mismatch is not in doubt.

## The "Enthusiast Key" — announced, then cancelled

Worth writing down because the first search result is misleading.

1. **Announced** with GTX 1080 (May 2016): 3-/4-way SLI "no longer recommended"
   but unlockable via a free **Enthusiast Key** — run an app to fingerprint the
   GPU, request a key from an NVIDIA site, flash it.
   <https://www.nvidia.com/en-us/geforce/news/geforce-gtx-1080-gaming-perfected/>
   <https://kolegite.com/EE_library/datasheets_and_manuals/GPU/GeForce_GTX_1080_Whitepaper_FINAL.pdf>

2. **Cancelled.** After PC Perspective tested 4-way and asked NVIDIA, the key
   programme was dropped entirely.
   <https://www.kitguru.net/components/graphic-cards/matthew-wilson/nvidia-ditches-enthusiast-key-limits-3-or-4-way-sli-to-specific-apps/>
   <https://www.techpowerup.com/223288/nvidia-geforce-pascal-3-way-and-4-way-sli-restricted-to-select-non-gaming-apps>
   <https://www.pcgamesn.com/nvidia-no-longer-require-enthusiast-key-for-3-way-and-4-way-gtx-10-series-sli-because-theyre-not-supporting-it-for-games>

3. **What replaced it:** no key, but 3-/4-way SLI engages **only for
   applications NVIDIA ships a profile for** — *"specific OC applications only,
   including Fire Strike, Unigine and Catzilla."* Games explicitly get nothing:
   *"the rare games that might have 'just worked' with three or four GPUs will
   not take advantage of more than two GTX 10-series cards."*
   NVIDIA's statement via PC Perspective: <https://pcper.com/2016/06/geforce-gtx-1080-and-1070-3-way-and-4-way-sli-will-not-be-enabled-for-games/>

So: **there is no key to obtain.** The mechanism is an application whitelist,
and it was benchmarks-only from the start.

## Driver support is the hard wall anyway

- NVIDIA's README marks SLI modes unsupported from **455.23.04**; ArchWiki flags
  its "Enabling SLI" section out of date for exactly that reason.
  <https://wiki.archlinux.org/title/NVIDIA>
- Linux lost 3-/4-GPU SLI configurations back in **376.66** (driver changelog,
  cited in the GTX 10-series SLI discussion).
- Installed driver is **550.163.01** — no SLI in any form.

Enabling SLI would mean installing a ~2021 driver (R470 branch) on a machine that
also runs CUDA 12.4 and Ollama's bundled runtimes. That is a real risk to the
working setup, not a config change.

## Why it would not help NeuroWare even if it worked

- **SLI splits the rendering of a frame** across GPUs (AFR / SFR / AA). It does
  not pool VRAM, does not span one context across devices, and does not
  accelerate GPGPU. NeuroWare's device is an OpenGL **compute** context.
- ArchWiki, on Pascal 3-/4-way: *"3-way and 4-way SLI may work for CUDA/OpenCL
  applications, but will most likely break all OpenGL applications."* That is
  the exact path the engine depends on.
- The engine creates one context and therefore uses one of the four cards; the
  measured 43.88 t/s is a single-GPU number.

The route that would actually use all four is explicit multi-GPU: one context
per GPU, layers or batch partitioned, activations moved between devices.

## Open questions, for when this is picked up

1. **Does the ROG 4-way bridge physically fit TITAN X Pascal?** Needs eyes on the
   case. If it does not seat, the question ends there.
2. **Is there any driver branch that still carries the 3-/4-way whitelist?** The
   mechanism lived in ~2016 Game Ready drivers. Check whether R470 (last branch
   with SLI) exposes `Sli`/`SliMode` on this card, and whether the OC profiles
   are still in it.
3. **What would an R470 downgrade cost?** Would it still drive these cards at
   full PCIe, and would it break the CUDA 12.4 / Ollama setup? Test on a
   removable boot or a snapshot first — do not downgrade in place.
4. **Is the PCIe Gen 1 report on GPU2/3 real?** `nvidia-smi --query-gpu=index,pcie.link.gen.current`.
   If those slots really train at Gen 1, a multi-GPU streaming design would be
   bottlenecked there regardless of SLI.
5. **Is it worth it at all?** Even a working 4-way SLI accelerates only
   whitelisted benchmark apps. The multi-GPU engine work is the only path with a
   real payoff, and it is a much larger project.

## Related

- `docs/hardware-findings.md` — the test bed's measured results.
- `docs/exotic-accelerators.md` — the argument for/against repurposed silicon.
- `docs/engine-status.md` — "Second host: chassis-pascal", which records the
  single-GPU baseline (43.88 t/s resident, 8.51 t/s streamed) this note is
  about.
