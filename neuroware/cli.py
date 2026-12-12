"""NeuroWare command line interface.

    neuroware probe                 # print this machine's capability profile
    neuroware plan -m model.gguf    # print the launch plan
    neuroware browse -m model.gguf --storage-bench summary.json
    neuroware run  -m model.gguf    # print the plan, then execute it

Set NEUROWARE_LLAMA_BIN to point at a llama.cpp ``llama-cli`` binary, or drop
one in ``bin/`` next to this file.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from typing import Any

from . import __version__
from .bandwidth import format_bandwidth, measure_bandwidth, predict_decode_tps
from .bench import format_bench, run_bench
from .browser import evaluate_model, format_browser, load_storage_bench
from .dispatch import format_plan, plan
from .functions import format_functions, functions_info
from .gguf import read_metadata
from .probe import probe
from .promote import evaluate, format_evaluation, load_trace, model_layout
from .tiers import GB, compute_placement, format_placement


def _find_llama(root: str | None = None) -> str:
    env = os.environ.get("NEUROWARE_LLAMA_BIN")
    if env:
        return env
    if root is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Prefer a binary that can actually execute here: a Windows .exe sitting in
    # bin/ is a fallback on Linux, not the first choice.
    native, foreign = (
        ("llama-cli", "llama-cli.exe")
        if sys.platform != "win32"
        else ("llama-cli.exe", "llama-cli")
    )
    for name in (native, foreign):
        candidate = os.path.join(root, "bin", name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which(native) or shutil.which(foreign) or native


def _read_model(path: str) -> dict[str, Any] | None:
    """Read GGUF metadata, or report a clean error instead of a traceback."""
    try:
        return read_metadata(path)
    except (ValueError, OSError) as exc:
        print(f"error: cannot read {path}: {exc}", file=sys.stderr)
        return None


def _cmd_probe(args: argparse.Namespace) -> int:
    profile = probe()
    if args.json:
        text = json.dumps(profile, indent=2)
        print(text)
    else:
        print(f"NeuroWare profile {profile.get('schema', '?')}")
        os_info = profile.get("os", {})
        cpu = profile.get("cpu", {})
        ram = profile.get("ram", {})
        gpu = profile.get("gpu", {})
        print(f"  os        : {os_info.get('system')} {os_info.get('release')} "
              f"(build {os_info.get('build')}, {os_info.get('machine')})")
        print(f"  cpu       : {cpu.get('name')}  "
              f"cores={cpu.get('cores')} threads={cpu.get('threads')}  "
              f"avx={cpu.get('avx')} avx2={cpu.get('avx2')} fma={cpu.get('fma')} "
              f"[{cpu.get('source')}]")
        print(f"  ram       : {ram.get('total_gb')} GB total, {ram.get('avail_gb')} GB free")
        if gpu.get("present"):
            primary = gpu.get("primary") or {}
            print(f"  gpu       : {primary.get('name')}  "
                  f"vram={primary.get('vram_gb')} GB  "
                  f"cc={primary.get('compute_capability')} "
                  f"({primary.get('compute_capability_source')})  "
                  f"driver={primary.get('driver_version')}")
        else:
            print("  gpu       : none detected")
        vulkan = gpu.get("vulkan") or {}
        print(f"  vulkan    : {'present' if vulkan.get('present') else 'absent'}"
              + (f" {vulkan.get('version')}" if vulkan.get("version") else ""))
        backends = profile.get("backends") or {}
        opencl = backends.get("opencl") or {}
        if opencl.get("present") and opencl.get("platforms"):
            for plat in opencl["platforms"]:
                for dev in plat.get("devices", []):
                    print(f"  opencl    : {plat.get('name')} | {dev.get('name')} "
                          f"| {dev.get('device_version')} | {dev.get('type')} "
                          f"| cu={dev.get('compute_units')} "
                          f"mem={dev.get('global_mem_gb')}GB")
        elif opencl.get("present"):
            print(f"  opencl    : present, no platform ({opencl.get('reason') or 'n/a'})")
        else:
            print(f"  opencl    : absent ({opencl.get('reason') or 'n/a'})")
        dml = backends.get("directml") or {}
        print(f"  directml  : {'present' if dml.get('present') else 'absent'}"
              + (" (d3d12 present)" if dml.get("d3d12_present") else ""))
        runtimes = backends.get("runtimes") or {}
        found = sorted(k for k, v in runtimes.items() if v and k not in ("python", "packages"))
        pkgs = runtimes.get("packages") or {}
        enabled = sorted(k for k, v in pkgs.items() if v)
        print(f"  runtimes  : {', '.join(found) if found else 'none detected'}")
        if enabled:
            print(f"  packages  : {', '.join(enabled)}")
        print(f"  backends  : {', '.join(gpu.get('backends') or ['cpu'])}")
        if gpu.get("blockers"):
            print("  blockers  :")
            for blocker in gpu["blockers"]:
                print(f"    - {blocker}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(profile, fh, indent=2)
        if not args.json:
            print(f"  written to {args.out}")
    return 0


def _cmd_functions(args: argparse.Namespace) -> int:
    report = functions_info()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_functions(report))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        if not args.json:
            print(f"\n  written to {args.out}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    profile = probe()
    functions = functions_info(profile)
    model = _read_model(args.model)
    if model is None:
        return 2
    llama = args.llama_bin or _find_llama()
    result = plan(
        profile,
        model,
        ctx=args.ctx,
        threads=args.threads,
        cache_type=args.cache_type,
        kv_offload=not args.no_kv_offload,
        llama_bin=llama,
        extra_args=args.extra,
        bandwidth=measure_bandwidth(args.model) if args.measure_bandwidth else None,
        functions=functions,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_plan(result))
        if not (os.path.exists(llama) or shutil.which(llama)):
            print("\n  (no llama-cli found; set NEUROWARE_LLAMA_BIN or pass --llama-bin)")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_bench(args.model)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_bench(report))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        if not args.json:
            print(f"\n  written to {args.out}")
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    trace = load_trace(args.trace)
    if not trace:
        print("no per-expert routing trace found in that file", file=sys.stderr)
        return 2
    meta = _read_model(args.model)
    if meta is None:
        return 2
    layout = model_layout(args.model)
    n_experts = meta.get("expert_count") or len(trace[0])
    expert_bytes = layout["expert_bytes"] / (len(trace) * n_experts)

    bw_ram, bw_vram = args.bw_ram, args.bw_vram
    if bw_ram is None or bw_vram is None:
        report = measure_bandwidth(args.model)
        bw_ram = bw_ram if bw_ram is not None else report["ram"]["gb_s"]
        bw_vram = bw_vram if bw_vram is not None else report["vram"].get("gb_s")
    if not bw_ram or not bw_vram:
        print("bandwidth unknown - pass --bw-ram and --bw-vram, or install numpy/onnxruntime",
              file=sys.stderr)
        return 2

    result = evaluate(
        trace,
        expert_bytes=expert_bytes,
        non_expert_bytes=layout["non_expert_bytes"],
        bw_ram=bw_ram,
        bw_vram=bw_vram,
        expert_vram_bytes=args.vram_gb * GB,
        active_experts=meta.get("expert_used_count") or 1,
    )
    print(format_evaluation(result))
    return 0


def _cmd_bandwidth(args: argparse.Namespace) -> int:
    report = measure_bandwidth(args.model)
    print(format_bandwidth(report))
    if args.model:
        model = _read_model(args.model)
        if model is None:
            return 2
        model_gb = model["file_size_gb"]
        print()
        print(f"  predicted decode for {model['name']} ({model_gb} GB):")
        for tier in ("ram", "vram", "disk"):
            value = report[tier].get("gb_s")
            tps = predict_decode_tps(model_gb, value)
            shown = f"{tps} tok/s" if tps else "n/a"
            print(f"    all in {tier:4s} : {shown}")
    return 0


def _cmd_tiers(args: argparse.Namespace) -> int:
    profile = probe()
    model = _read_model(args.model)
    if model is None:
        return 2
    kwargs: dict = {"cache_type": args.cache_type, "kv_offload": not args.no_kv_offload}
    if args.ctx is not None:
        kwargs["ctx"] = args.ctx
    if args.measure_bandwidth:
        kwargs["bandwidth"] = measure_bandwidth(args.model)
    kwargs["functions"] = functions_info(profile)
    result = compute_placement(profile, model, **kwargs)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_placement(result))
    return 0


def _cmd_browse(args: argparse.Namespace) -> int:
    try:
        storage = load_storage_bench(args.storage_bench)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"browse: {exc}", file=sys.stderr)
        return 2

    model = _read_model(args.model)
    if model is None:
        return 2

    plan_result = None
    plan_error = None
    try:
        profile = probe()
        functions = functions_info(profile)
        plan_result = plan(
            profile,
            model,
            ctx=args.ctx,
            cache_type=args.cache_type,
            functions=functions,
        )
    except Exception as exc:  # the storage verdict must survive a plan failure
        plan_error = str(exc)

    effective_ctx = (
        args.ctx
        or (plan_result or {}).get("context")
        or model.get("context_length")
        or 4096
    )
    report = evaluate_model(
        model,
        storage,
        ctx=effective_ctx,
        cache_type=args.cache_type,
        verify_model=args.verify_model,
        resident_host_plan=plan_result,
    )
    if plan_error:
        report["warnings"].append(f"resident/host plan unavailable: {plan_error}")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_browser(report))
        if plan_error:
            print(f"\n  note: resident/host plan unavailable: {plan_error}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        if not args.json:
            print(f"\n  written to {args.out}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    profile = probe()
    functions = functions_info(profile)
    model = _read_model(args.model)
    if model is None:
        return 2
    result = plan(
        profile,
        model,
        ctx=args.ctx,
        threads=args.threads,
        cache_type=args.cache_type,
        kv_offload=not args.no_kv_offload,
        llama_bin=args.llama_bin or _find_llama(),
        extra_args=args.extra,
        bandwidth=measure_bandwidth(args.model) if args.measure_bandwidth else None,
        functions=functions,
    )
    print(format_plan(result))
    print()
    if args.dry_run:
        print("(dry run - not executing)")
        return 0
    command = result["command"]
    if not os.path.exists(command[0]) and not shutil.which(command[0]):
        print(f"error: llama binary not found: {command[0]}", file=sys.stderr)
        print("set NEUROWARE_LLAMA_BIN or pass --llama-bin", file=sys.stderr)
        return 2
    sys.stdout.flush()
    sys.stderr.flush()
    return subprocess.run(command).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neuroware",
        description="Inference planning for sub-optimal and legacy hardware.",
    )
    parser.add_argument("--version", action="version", version=f"NeuroWare {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="profile this machine's inference capability")
    p_probe.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_probe.add_argument("--out", metavar="FILE", help="also write the JSON profile to FILE")
    p_probe.set_defaults(func=_cmd_probe)

    p_functions = sub.add_parser(
        "functions", help="enumerate which compute functions this machine can drive"
    )
    p_functions.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_functions.add_argument("--out", metavar="FILE", help="also write the JSON report to FILE")
    p_functions.set_defaults(func=_cmd_functions)

    def add_plan_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("-m", "--model", required=True, help="path to a GGUF model")
        p.add_argument("--ctx", type=int, default=None, help="context length (default: auto)")
        p.add_argument("--threads", type=int, default=None, help="worker threads (default: cores)")
        p.add_argument("--cache-type", default="f16", choices=["f16", "bf16", "q8_0", "q4_0"],
                       help="KV cache element type (default: f16)")
        p.add_argument("--no-kv-offload", action="store_true", help="keep the KV cache on the host")
        p.add_argument("--llama-bin", default=None, help="path to llama-cli")
        p.add_argument("--extra", action="append", default=[], metavar="FLAG",
                       help="extra flag to pass through (repeatable)")
        p.add_argument("--measure-bandwidth", action="store_true",
                       help="measure tier bandwidth first, making the offload decision conditional on it")
        p.add_argument("--json", action="store_true", help="emit machine-readable JSON")
        p.add_argument("--out", metavar="FILE", help="also write the JSON plan to FILE")

    p_plan = sub.add_parser("plan", help="compute the launch plan for a model")
    add_plan_args(p_plan)
    p_plan.set_defaults(func=_cmd_plan)

    p_bench = sub.add_parser("bench", help="benchmark every memory/compute path this machine has")
    p_bench.add_argument("-m", "--model", default=None,
                         help="also predict decode speed for this GGUF model")
    p_bench.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_bench.add_argument("--out", metavar="FILE", help="also write the JSON report to FILE")
    p_bench.set_defaults(func=_cmd_bench)

    p_promote = sub.add_parser("promote", help="does promoting hot blocks to the fast tier pay off?")
    p_promote.add_argument("-t", "--trace", required=True, metavar="IMATRIX.GGUF",
                           help="llama-imatrix output (--output-format gguf)")
    p_promote.add_argument("-m", "--model", required=True, help="the GGUF model the trace came from")
    p_promote.add_argument("--vram-gb", type=float, default=3.0,
                           help="VRAM available to experts, in GB (default: 3.0)")
    p_promote.add_argument("--bw-ram", type=float, default=None, help="host bandwidth in GB/s")
    p_promote.add_argument("--bw-vram", type=float, default=None, help="device bandwidth in GB/s")
    p_promote.set_defaults(func=_cmd_promote)

    p_bw = sub.add_parser("bandwidth", help="measure what each memory tier is worth, in GB/s")
    p_bw.add_argument("-m", "--model", default=None,
                      help="also predict decode speed for this GGUF model")
    p_bw.set_defaults(func=_cmd_bandwidth)

    p_tiers = sub.add_parser("tiers", help="show which memory tier each part of the model lives in")
    p_tiers.add_argument("-m", "--model", required=True, help="path to a GGUF model")
    p_tiers.add_argument("--ctx", type=int, default=None, help="context length (default: auto)")
    p_tiers.add_argument("--cache-type", default="f16", choices=["f16", "bf16", "q8_0", "q4_0"],
                         help="KV cache element type (default: f16)")
    p_tiers.add_argument("--no-kv-offload", action="store_true", help="keep the KV cache on the host")
    p_tiers.add_argument("--measure-bandwidth", action="store_true",
                         help="measure tier bandwidth first, making the offload decision conditional on it")
    p_tiers.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_tiers.set_defaults(func=_cmd_tiers)

    p_browse = sub.add_parser(
        "browse",
        help="phase 1: one local GGUF vs a recorded Stage 0 storage bench (decline-aware)",
    )
    p_browse.add_argument("-m", "--model", required=True, help="path to a GGUF model")
    p_browse.add_argument("--storage-bench", required=True, metavar="SUMMARY_JSON",
                         help="Stage 0 final summary.json from the storage micro-benchmark")
    p_browse.add_argument("--ctx", type=int, default=4096,
                         help="context length for the resident/host plan (default: 4096)")
    p_browse.add_argument("--cache-type", default="f16",
                         choices=["f16", "bf16", "q8_0", "q4_0"],
                         help="KV cache element type for the plan (default: f16)")
    p_browse.add_argument("--verify-model", action="store_true",
                         help="SHA-256 the model and compare it with the bench fingerprint")
    p_browse.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_browse.add_argument("--out", metavar="FILE", help="also write the JSON report to FILE")
    p_browse.set_defaults(func=_cmd_browse)

    p_run = sub.add_parser("run", help="compute the plan, then execute it")
    add_plan_args(p_run)
    p_run.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
