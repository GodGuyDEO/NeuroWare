#!/usr/bin/env python3
"""machine_specs.py — one machine's hardware and probe-environment record.

Part of the per-machine test battery (`tools/machine_test.sh` / `.ps1`). Writes
two views of the same data:

    <out-dir>/hardware.json   machine-readable, diffable between hosts
    <out-dir>/hardware.txt    the same, for reading

Standard library only. Read-only: it never installs, mounts or modifies
anything. Anything it cannot read is recorded as ``null``/absent with a
``source``/``reason``, never guessed.

    python3 tools/machine_specs.py --out-dir results/machines/<host>-<date>
    python3 tools/machine_specs.py --out-dir OUT --label "Dell M11x R2"

The rule this follows is the project's first: **probe the runtime, not the
spec sheet**. A CPU model string is recorded next to the flags the kernel
actually exposes; a GPU is recorded with the driver the OS loaded, not the
vendor's specification.
"""

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys

FLAG_KEYS = ("avx", "avx2", "avx512f", "fma", "sse4_2", "ssse3", "hypervisor")


def _run(cmd, timeout=20):
    """Run a command, return (ok, stdout+stderr text). Never raises."""
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout, text=True, errors="replace")
        return p.returncode == 0, (p.stdout or "").strip()
    except Exception as exc:  # noqa: BLE001 - a probe must not raise
        return False, "%s: %s" % (type(exc).__name__, exc)


def _first_line(text):
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()
    return None


def cpu_linux():
    model = None
    flags = set()
    cores = os.cpu_count()
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            info = fh.read()
    except OSError:
        info = ""
    m = re.search(r"^model name\s*:\s*(.+)$", info, re.M)
    if m:
        model = m.group(1).strip()
    m = re.search(r"^flags\s*:\s*(.+)$", info, re.M)
    if m:
        flags = set(m.group(1).split())
    m = re.search(r"^cpu cores\s*:\s*(\d+)", info, re.M)
    if m:
        cores = int(m.group(1))
    out = {
        "model": model,
        "cores": cores,
        "threads": os.cpu_count(),
        "flags": {k: (k in flags) for k in FLAG_KEYS},
        "flag_count": len(flags),
        "source": "cpuinfo-flags",
    }
    if "avx" not in flags:
        # Not a complaint - a fact. Several virtualised/mobile parts expose a
        # model name that out-promises the flag word.
        out["note"] = ("/proc/cpuinfo exposes no avx flag; the planner must trust "
                       "this, not the model name")
    return out


def cpu_windows():
    ok, text = _run(["wmic", "cpu", "get", "Name,NumberOfCores,NumberOfLogicalProcessors",
                     "/format:list"])
    out = {"model": None, "cores": None, "threads": None, "flags": {},
           "source": "wmic"}
    if ok:
        for line in text.splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                if k == "Name":
                    out["model"] = v.strip()
                elif k == "NumberOfCores":
                    out["cores"] = int(v) if v.strip().isdigit() else None
                elif k == "NumberOfLogicalProcessors":
                    out["threads"] = int(v) if v.strip().isdigit() else None
    if out["model"] is None:
        out["model"] = os.environ.get("PROCESSOR_IDENTIFIER")
        out["source"] = "PROCESSOR_IDENTIFIER"
    return out


def memory_linux():
    total = avail = None
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) / 1048576.0
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return {"total_gb": None if total is None else round(total, 2),
            "available_gb": None if avail is None else round(avail, 2),
            "source": "/proc/meminfo"}


def memory_windows():
    try:
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
        gb = 1024.0 ** 3
        return {"total_gb": round(stat.ullTotalPhys / gb, 2),
                "available_gb": round(stat.ullAvailPhys / gb, 2),
                "source": "GlobalMemoryStatusEx"}
    except Exception:  # noqa: BLE001
        return {"total_gb": None, "available_gb": None, "source": "unavailable"}


def gpus_linux():
    gpus = []
    ok, text = _run(["lspci"])
    if ok:
        for line in text.splitlines():
            if re.search(r"vga|3d controller|display controller", line, re.I):
                gpus.append({"pci": line.strip(), "source": "lspci"})
    ok, text = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,pci.bus_id",
                     "--format=csv,noheader"])
    if ok and text:
        for i, line in enumerate(text.splitlines()):
            parts = [p.strip() for p in line.split(",")]
            rec = {"name": parts[0] if parts else None,
                   "driver": parts[1] if len(parts) > 1 else None,
                   "vram": parts[2] if len(parts) > 2 else None,
                   "source": "nvidia-smi"}
            if i < len(gpus):
                gpus[i].update(rec)
            else:
                gpus.append(rec)
    if not gpus:
        gpus.append({"pci": None, "name": None, "driver": None,
                     "reason": "no VGA/3D device reported by lspci", "source": "lspci"})
    dri = []
    try:
        dri = sorted(os.listdir("/dev/dri")) if os.path.isdir("/dev/dri") else []
    except OSError:
        pass
    return {"devices": gpus, "dri_nodes": dri, "source": "lspci+nvidia-smi"}


def gpus_windows():
    ok, text = _run(["powershell", "-NoProfile", "-Command",
                     "Get-CimInstance Win32_VideoController | "
                     "Select-Object Name,DriverVersion,AdapterRAM | ConvertTo-Json -Compress"])
    devices = []
    if ok and text:
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                data = [data]
            for d in data:
                devices.append({"name": d.get("Name"), "driver": d.get("DriverVersion"),
                                "vram": d.get("AdapterRAM"), "source": "CIM"})
        except json.JSONDecodeError:
            pass
    if not devices:
        devices.append({"name": None, "reason": "Win32_VideoController unavailable",
                        "source": "CIM"})
    return {"devices": devices, "source": "CIM"}


def display_env():
    return {"DISPLAY": os.environ.get("DISPLAY"),
            "WAYLAND_DISPLAY": os.environ.get("WAYLAND_DISPLAY"),
            "XDG_SESSION_TYPE": os.environ.get("XDG_SESSION_TYPE"),
            "headless": not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))}


def disk_free(path):
    try:
        usage = shutil.disk_usage(path)
        return {"path": path, "free_gb": round(usage.free / 1073741824.0, 1),
                "total_gb": round(usage.total / 1073741824.0, 1), "source": "shutil.disk_usage"}
    except Exception as exc:  # noqa: BLE001
        return {"path": path, "free_gb": None, "reason": str(exc), "source": "unavailable"}


def toolchain():
    out = {"python": sys.version.split()[0], "source": "runtime"}
    for name, cmd in (("g++", ["g++", "--version"]), ("clang++", ["clang++", "--version"]),
                      ("cl", ["cl"]), ("cmake", ["cmake", "--version"])):
        path = shutil.which(name)
        if not path:
            out[name] = None
            continue
        ok, text = _run([path] + cmd[1:], timeout=15)
        line = _first_line(text) if ok else "present, --version failed"
        # "g++ (Debian 14.2.0-19) 14.2.0" already names the program; the
        # renderer prefixes the name again, so drop the duplicate.
        if line.startswith(name + " "):
            line = line[len(name) + 1:].strip()
        out[name] = line
    return out


def probe_env(tree):
    """Which optional probe packages the current interpreter can import."""
    env = {}
    for mod in ("numpy", "moderngl", "glcontext", "pyopencl", "onnx"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "present")
        except Exception:  # noqa: BLE001
            env[mod] = None
    env["source"] = "import-in-current-interpreter"
    ref = os.path.join(tree, ".venv-reference")
    env["venv_reference_present"] = os.path.isdir(ref)
    return env


def collect(tree):
    is_win = platform.system() == "Windows"
    label = os.environ.get("NEUROWARE_MACHINE") or platform.node() or "unknown"
    return {
        "schema": "neuroware.machine-specs/1",
        "label": label,
        "hostname": platform.node(),
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "os": {"system": platform.system(), "release": platform.release(),
               "version": platform.version(), "kernel": platform.release(),
               "arch": platform.architecture()[0], "machine": platform.machine()},
        "cpu": cpu_windows() if is_win else cpu_linux(),
        "memory": memory_windows() if is_win else memory_linux(),
        "gpu": gpus_windows() if is_win else gpus_linux(),
        "display": display_env(),
        "disk": disk_free(tree),
        "toolchain": toolchain(),
        "probe_env": probe_env(tree),
    }


def render_text(spec):
    L = []
    L.append("=== NeuroWare machine specs ===")
    L.append("label      : %s" % spec["label"])
    L.append("hostname   : %s" % spec["hostname"])
    L.append("date       : %s" % spec["date_utc"])
    o = spec["os"]
    L.append("os         : %s %s (%s, %s)" % (o["system"], o["release"], o["arch"], o["machine"]))
    c = spec["cpu"]
    L.append("cpu        : %s" % c.get("model"))
    L.append("cores      : %s cores / %s threads" % (c.get("cores"), c.get("threads")))
    L.append("cpu flags  : %s  [%s]" % (" ".join(k for k, v in c.get("flags", {}).items() if v),
                                        c.get("source")))
    m = spec["memory"]
    L.append("ram        : %s GB total, %s GB available" % (m.get("total_gb"), m.get("available_gb")))
    L.append("display    : %s" % ("headless" if spec["display"]["headless"] else
                                  "DISPLAY=%s WAYLAND=%s" % (spec["display"]["DISPLAY"],
                                                            spec["display"]["WAYLAND_DISPLAY"])))
    L.append("gpus       :")
    for g in spec["gpu"].get("devices", []):
        if g.get("name"):
            L.append("  - %s | driver %s | %s | %s" % (g.get("name"), g.get("driver"),
                                                       g.get("vram"), g.get("source")))
        else:
            L.append("  - %s | %s" % (g.get("pci") or g.get("reason"), g.get("source")))
    if spec["gpu"].get("dri_nodes"):
        L.append("  dri      : %s" % ", ".join(spec["gpu"]["dri_nodes"]))
    d = spec["disk"]
    L.append("disk       : %s GB free of %s GB (%s)" % (d.get("free_gb"), d.get("total_gb"), d.get("path")))
    t = spec["toolchain"]
    L.append("toolchain  : python %s | g++ %s | clang++ %s" % (
        t.get("python"), t.get("g++"), t.get("clang++")))
    p = spec["probe_env"]
    L.append("probe env  : numpy=%s moderngl=%s pyopencl=%s onnx=%s | venv-reference=%s" % (
        p.get("numpy"), p.get("moderngl"), p.get("pyopencl"), p.get("onnx"),
        p.get("venv_reference_present")))
    for note in spec.get("notes", []):
        L.append("note       : %s" % note)
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tree", default=os.getcwd())
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    if args.label:
        os.environ["NEUROWARE_MACHINE"] = args.label
    os.makedirs(args.out_dir, exist_ok=True)
    spec = collect(os.path.abspath(args.tree))
    with open(os.path.join(args.out_dir, "hardware.json"), "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2, sort_keys=True)
        fh.write("\n")
    with open(os.path.join(args.out_dir, "hardware.txt"), "w", encoding="utf-8") as fh:
        fh.write(render_text(spec))
    print(render_text(spec), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
