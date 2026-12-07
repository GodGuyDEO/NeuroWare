#!/usr/bin/env python3
"""gl-device-enum.py — enumerate EGL devices and report each one's GL level.

Why this exists: `core/engine.cpp` and `neuroware/linux_probe.py` both call
`eglGetDisplay(EGL_DEFAULT_DISPLAY)`. On a headless box (no DISPLAY, no
Wayland) that fails with "eglInitialize failed", and the machine is reported
CPU-only even when usable GL devices are present. This tool enumerates EGL
devices explicitly (EGL_EXT_device_enumeration + EGL_EXT_platform_device) and
reports the highest *core* context each one will actually give, so "no GL" is
a measurement of the hardware rather than a failure of the probe.

Read-only, stdlib only (ctypes), Linux only.

    python3 tools/gl-device-enum.py          # human readable
    python3 tools/gl-device-enum.py --json

The last section is the verdict: the engine's compute path needs a 4.3 core
context, but `core/engine.cpp` requests 4.6 core, so 4.6 is what it gets or
refuses. Report the highest core version actually granted, not the request.
"""

import ctypes
import json
import sys

EGL_PLATFORM_DEVICE_EXT = 0x313F
EGL_OPENGL_API = 0x30A2
EGL_SURFACE_TYPE = 0x3033
EGL_PBUFFER_BIT = 0x0001
EGL_RENDERABLE_TYPE = 0x3040
EGL_OPENGL_BIT = 0x0008
EGL_NONE = 0x3038
EGL_CTX_MAJOR = 0x3098
EGL_CTX_MINOR = 0x30FB
EGL_CTX_PROFILE_MASK = 0x30FD
EGL_CORE_PROFILE_BIT = 0x00000001
EGL_VENDOR = 0x3053
EGL_CLIENT_APIS = 0x308D

GL_VENDOR = 0x1F00
GL_RENDERER = 0x1F01
GL_VERSION = 0x1F02

# Highest first: the engine asks for 4.6 core, so that is the first try.
CORE_VERSIONS = [(4, 6), (4, 5), (4, 3), (3, 3)]


def _bind(egl):
    """Resolve the entry points we need; return None if the driver lacks them."""
    get_proc = egl.eglGetProcAddress
    get_proc.restype = ctypes.c_void_p
    get_proc.argtypes = [ctypes.c_char_p]

    get_platform_display = get_proc(b"eglGetPlatformDisplayEXT")
    query_devices = get_proc(b"eglQueryDevicesEXT")
    if not get_platform_display or not query_devices:
        return None
    return (
        ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)(
            get_platform_display
        ),
        ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))(
            query_devices
        ),
        ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_uint)(get_proc(b"glGetString")),
    )


def _string(fn, display, name):
    p = fn(display, name)
    return p.decode("utf-8", "replace") if p else ""


def _gl_string(fn, name):
    p = fn(name)
    return p.decode("utf-8", "replace") if p else ""


def enumerate_devices(egl, get_platform_display, query_devices, glGetString):
    n = ctypes.c_int(0)
    query_devices(0, None, ctypes.byref(n))
    if n.value <= 0:
        return []
    devices = (ctypes.c_void_p * n.value)()
    query_devices(n.value, devices, ctypes.byref(n))

    cfg = (ctypes.c_int * 5)(
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE
    )
    out = []
    for i in range(n.value):
        rec = {"index": i}
        display = get_platform_display(EGL_PLATFORM_DEVICE_EXT, devices[i], None)
        major, minor = ctypes.c_int(), ctypes.c_int()
        if not display or not egl.eglInitialize(
            display, ctypes.byref(major), ctypes.byref(minor)
        ):
            rec["error"] = "eglInitialize failed"
            out.append(rec)
            continue
        rec["egl_version"] = "%d.%d" % (major.value, minor.value)
        rec["egl_vendor"] = _string(egl.eglQueryString, display, EGL_VENDOR)
        rec["egl_client_apis"] = _string(egl.eglQueryString, display, EGL_CLIENT_APIS)
        egl.eglBindAPI(EGL_OPENGL_API)

        config = ctypes.c_void_p()
        n_configs = ctypes.c_int(0)
        egl.eglChooseConfig(display, cfg, ctypes.byref(config), 1, ctypes.byref(n_configs))
        if n_configs.value < 1:
            rec["error"] = "no EGL config for desktop OpenGL"
            out.append(rec)
            continue

        # Highest core context the driver will actually grant.
        rec["gl_core"] = None
        for major_v, minor_v in CORE_VERSIONS:
            ctx_attribs = (ctypes.c_int * 7)(
                EGL_CTX_MAJOR, major_v,
                EGL_CTX_MINOR, minor_v,
                EGL_CTX_PROFILE_MASK, EGL_CORE_PROFILE_BIT,
                EGL_NONE,
            )
            ctx = egl.eglCreateContext(display, config, None, ctx_attribs)
            if not ctx:
                continue
            if not egl.eglMakeCurrent(display, None, None, ctx):
                continue
            rec["gl_core"] = "%d.%d" % (major_v, minor_v)
            rec["gl_version"] = _gl_string(glGetString, GL_VERSION)
            rec["gl_renderer"] = _gl_string(glGetString, GL_RENDERER)
            rec["gl_vendor"] = _gl_string(glGetString, GL_VENDOR)
            egl.eglMakeCurrent(display, None, None, None)
            break
        if rec["gl_core"] is None:
            rec["error"] = "no core profile context (compatibility-only driver)"
        out.append(rec)
    return out


def main():
    as_json = "--json" in sys.argv[1:]
    try:
        egl = ctypes.CDLL("libEGL.so.1")
    except OSError as exc:
        print("libEGL.so.1: %s" % exc)
        return 1
    egl.eglInitialize.restype = ctypes.c_int
    egl.eglInitialize.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
    ]
    egl.eglBindAPI.restype = ctypes.c_int
    egl.eglBindAPI.argtypes = [ctypes.c_uint]
    egl.eglChooseConfig.restype = ctypes.c_int
    egl.eglChooseConfig.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    egl.eglCreateContext.restype = ctypes.c_void_p
    egl.eglCreateContext.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    ]
    egl.eglMakeCurrent.restype = ctypes.c_int
    egl.eglMakeCurrent.argtypes = [ctypes.c_void_p] * 4
    egl.eglQueryString.restype = ctypes.c_char_p
    egl.eglQueryString.argtypes = [ctypes.c_void_p, ctypes.c_uint]

    bound = _bind(egl)
    if bound is None:
        print("this EGL lacks EGL_EXT_device_enumeration / EGL_EXT_platform_device")
        return 1
    get_platform_display, query_devices, glGetString = bound

    # The default-display path the engine and linux_probe.py use, for contrast.
    egl.eglGetDisplay.restype = ctypes.c_void_p
    egl.eglGetDisplay.argtypes = [ctypes.c_void_p]
    default = egl.eglGetDisplay(None)
    major, minor = ctypes.c_int(), ctypes.c_int()
    default_ok = bool(default) and bool(
        egl.eglInitialize(default, ctypes.byref(major), ctypes.byref(minor))
    )

    devices = enumerate_devices(egl, get_platform_display, query_devices, glGetString)

    if as_json:
        print(json.dumps(
            {"default_display_initialises": default_ok, "devices": devices},
            indent=2, sort_keys=True))
        return 0

    print("=== EGL device enumeration (tools/gl-device-enum.py) ===")
    print("default display (what engine.cpp / linux_probe.py use): %s"
          % ("initialises" if default_ok else "FAILS -- headless, no DISPLAY"))
    for rec in devices:
        if rec.get("error"):
            print("  device %d: %s" % (rec["index"], rec["error"]))
            continue
        print("  device %d: EGL %s  core %s  %s / %s"
              % (rec["index"], rec["egl_version"], rec["gl_core"],
                 rec.get("gl_vendor", ""), rec.get("gl_renderer", "")))
    print("")
    print("engine floor: core %s requested; %s required by the shaders."
          % ("4.6", "4.3"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
