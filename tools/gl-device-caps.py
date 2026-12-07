#!/usr/bin/env python3
"""gl-device-caps.py — what can each EGL device actually do?

    python tools/gl-device-caps.py            # human readable
    python tools/gl-device-caps.py --json

Why this exists: `tools/gl-device-enum.py` reports the highest core GL version
each EGL device will grant, and nothing else. `tools/precision_paths.py` and
`tools/shader_paths.py` go the other way — they call
`moderngl.create_standalone_context(require=460)`, which is GLX-only and always
lands on the *default* device. On a host whose real GPU is below GL 4.6 the two
never meet: the card is invisible to the probes, and a green result belongs to
llvmpipe.

This enumerates EGL devices explicitly (`EGL_EXT_device_enumeration` +
`EGL_EXT_platform_device`), creates the highest core context each one grants,
and reports the identity, the extension list filtered to what a dequant /
texture / compute engine cares about, and the resource limits that decide what
fits. It names the renderer, so a number can always be attributed to a device.

Read-only, stdlib only (ctypes), Linux only.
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
GL_NUM_EXTENSIONS = 0x821D
GL_EXTENSIONS = 0x1F03
GL_SHADING_LANGUAGE_VERSION = 0x8B8C

# Highest first: the engine asks for 4.6 core, so that is the first try.
CORE_VERSIONS = ((4, 6), (4, 5), (4, 3), (3, 3))

LIMITS = [
    ("GL_MAX_TEXTURE_SIZE", 0x0D33),
    ("GL_MAX_3D_TEXTURE_SIZE", 0x0807),
    ("GL_MAX_ARRAY_TEXTURE_LAYERS", 0x88FF),
    ("GL_MAX_TEXTURE_BUFFER_SIZE", 0x8C2B),
    ("GL_MAX_TEXTURE_IMAGE_UNITS", 0x8872),
    ("GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS", 0x8B4C),
    ("GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS", 0x8B4D),
    ("GL_MAX_UNIFORM_BLOCK_SIZE", 0x8A30),
    ("GL_MAX_UNIFORM_BUFFER_BINDINGS", 0x8A2F),
    ("GL_MAX_VERTEX_UNIFORM_COMPONENTS", 0x8B4A),
    ("GL_MAX_FRAGMENT_UNIFORM_COMPONENTS", 0x8B49),
    ("GL_MAX_DRAW_BUFFERS", 0x8824),
    ("GL_MAX_COLOR_ATTACHMENTS", 0x8CDF),
    ("GL_MAX_SAMPLES", 0x8D57),
    ("GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS", 0x8C80),
]

# Extensions that decide whether a dequant/texture/compute engine can run.
KEYWORDS = (
    "compute", "shader_image", "shader_bit", "shader_clock", "integer",
    "texture_buffer", "texture_gather", "gpu_shader", "image_atomic",
    "tessellation", "geometry_shader", "instanced", "es2_compatibility",
    "es3", "uniform_buffer", "shader_storage", "bindless",
)

# The specific functions an engine asks for, spelled out so "no" is a result.
FUNCTIONS = [
    ("compute_shader", ("GL_ARB_compute_shader",)),
    ("shader_storage_buffer", ("GL_ARB_shader_storage_buffer_object",)),
    ("image_load_store", ("GL_ARB_shader_image_load_store",)),
    ("gpu_shader5", ("GL_ARB_gpu_shader5",)),
    ("integer_textures", ("GL_EXT_texture_integer",)),
]


def bind(egl):
    """Resolve the EGL entry points this probe needs."""
    P = egl.eglGetProcAddress
    P.restype = ctypes.c_void_p
    P.argtypes = [ctypes.c_char_p]

    def f(name, restype, argtypes):
        p = P(name)
        if not p:
            return None
        return ctypes.CFUNCTYPE(restype, *argtypes)(p)

    return {
        "get_platform_display": ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p
        )(P(b"eglGetPlatformDisplayEXT")),
        "query_devices": ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
        )(P(b"eglQueryDevicesEXT")),
        "glGetString": ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_uint)(P(b"glGetString")),
        "glGetStringi": ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint)(
            P(b"glGetStringi")),
        "glGetIntegerv": ctypes.CFUNCTYPE(None, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))(
            P(b"glGetIntegerv")),
    }


def probe_device(egl, b, index, device):
    """Highest core context this device grants, and what it exposes."""
    rec = {"index": index}
    display = b["get_platform_display"](EGL_PLATFORM_DEVICE_EXT, device, None)
    major, minor = ctypes.c_int(), ctypes.c_int()
    if not display or not egl.eglInitialize(display, ctypes.byref(major), ctypes.byref(minor)):
        rec["error"] = "eglInitialize failed"
        return rec
    rec["egl_version"] = "%d.%d" % (major.value, minor.value)
    rec["egl_vendor"] = (egl.eglQueryString(display, EGL_VENDOR) or b"").decode("utf-8", "replace")
    rec["egl_client_apis"] = (egl.eglQueryString(display, EGL_CLIENT_APIS) or b"").decode("utf-8", "replace")
    egl.eglBindAPI(EGL_OPENGL_API)

    cfg = (ctypes.c_int * 5)(EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
                             EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE)
    config = ctypes.c_void_p()
    ncfg = ctypes.c_int(0)
    egl.eglChooseConfig(display, cfg, ctypes.byref(config), 1, ctypes.byref(ncfg))
    if ncfg.value < 1:
        rec["error"] = "no EGL config for desktop OpenGL"
        return rec

    ctx = None
    for mv, nv in CORE_VERSIONS:
        attribs = (ctypes.c_int * 7)(EGL_CTX_MAJOR, mv, EGL_CTX_MINOR, nv,
                                     EGL_CTX_PROFILE_MASK, EGL_CORE_PROFILE_BIT, EGL_NONE)
        c = egl.eglCreateContext(display, config, None, attribs)
        if c and egl.eglMakeCurrent(display, None, None, c):
            ctx = c
            rec["gl_core"] = "%d.%d" % (mv, nv)
            break
        if c:
            egl.eglMakeCurrent(display, None, None, None)
    if ctx is None:
        rec["error"] = "no core profile context granted (compatibility-only driver)"
        return rec

    def s(name):
        p = b["glGetString"](name)
        return p.decode("utf-8", "replace") if p else ""

    rec["gl_version"] = s(GL_VERSION)
    rec["gl_renderer"] = s(GL_RENDERER)
    rec["gl_vendor"] = s(GL_VENDOR)
    rec["glsl_version"] = s(GL_SHADING_LANGUAGE_VERSION)

    n_ext = ctypes.c_int(0)
    b["glGetIntegerv"](GL_NUM_EXTENSIONS, ctypes.byref(n_ext))
    exts = []
    if b["glGetStringi"] and n_ext.value > 0:
        for k in range(n_ext.value):
            e = b["glGetStringi"](GL_EXTENSIONS, k)
            if e:
                exts.append(e.decode("utf-8", "replace"))
    rec["extension_count"] = len(exts)
    rec["extensions_relevant"] = sorted(
        {e for e in exts if any(k in e.lower() for k in KEYWORDS)})
    rec["functions"] = {label: any(n in exts for n in names) for label, names in FUNCTIONS}

    lim = {}
    for name, enum in LIMITS:
        v = ctypes.c_int(0)
        b["glGetIntegerv"](enum, ctypes.byref(v))
        if v.value:
            lim[name] = v.value
    rec["limits"] = lim
    egl.eglMakeCurrent(display, None, None, None)
    return rec


def main():
    as_json = "--json" in sys.argv[1:]
    try:
        egl = ctypes.CDLL("libEGL.so.1")
    except OSError as exc:
        print("libEGL.so.1: %s" % exc)
        return 1
    egl.eglInitialize.restype = ctypes.c_int
    egl.eglInitialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    egl.eglBindAPI.restype = ctypes.c_int
    egl.eglBindAPI.argtypes = [ctypes.c_uint]
    egl.eglChooseConfig.restype = ctypes.c_int
    egl.eglChooseConfig.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    egl.eglCreateContext.restype = ctypes.c_void_p
    egl.eglCreateContext.argtypes = [ctypes.c_void_p] * 4
    egl.eglMakeCurrent.restype = ctypes.c_int
    egl.eglMakeCurrent.argtypes = [ctypes.c_void_p] * 4
    egl.eglQueryString.restype = ctypes.c_char_p
    egl.eglQueryString.argtypes = [ctypes.c_void_p, ctypes.c_uint]

    b = bind(egl)
    if not b["get_platform_display"] or not b["query_devices"]:
        print("this EGL lacks EGL_EXT_device_enumeration / EGL_EXT_platform_device")
        return 1

    # The default-display path the engine and linux_probe.py use, for contrast.
    egl.eglGetDisplay.restype = ctypes.c_void_p
    egl.eglGetDisplay.argtypes = [ctypes.c_void_p]
    default = egl.eglGetDisplay(None)
    major, minor = ctypes.c_int(), ctypes.c_int()
    default_ok = bool(default) and bool(egl.eglInitialize(default, ctypes.byref(major), ctypes.byref(minor)))

    n = ctypes.c_int(0)
    b["query_devices"](0, None, ctypes.byref(n))
    devices = (ctypes.c_void_p * max(n.value, 1))()
    b["query_devices"](n.value, devices, ctypes.byref(n))
    recs = [probe_device(egl, b, i, devices[i]) for i in range(n.value)]

    if as_json:
        print(json.dumps({"default_display_initialises": default_ok, "devices": recs},
                         indent=2, sort_keys=True))
        return 0

    print("=== EGL device capabilities (tools/gl-device-caps.py) ===")
    print("default display (what engine.cpp / linux_probe.py use): %s"
          % ("initialises" if default_ok else "FAILS -- headless, no DISPLAY"))
    for r in recs:
        print("=" * 72)
        if r.get("error"):
            print("device %d: %s" % (r["index"], r["error"]))
            continue
        print("device %d  EGL %s  %s  core %s" % (r["index"], r["egl_version"],
                                                  r["egl_vendor"], r["gl_core"]))
        print("  GL_VERSION  : %s" % r["gl_version"])
        print("  GL_RENDERER : %s" % r["gl_renderer"])
        print("  GLSL        : %s" % r["glsl_version"])
        print("  functions   : " + "  ".join("%s=%s" % (k, "yes" if v else "NO")
                                             for k, v in sorted(r["functions"].items())))
        print("  extensions  : %d total, %d relevant" % (r["extension_count"],
                                                         len(r["extensions_relevant"])))
        for e in r["extensions_relevant"]:
            print("      %s" % e)
        print("  limits      :")
        for k, v in sorted(r["limits"].items()):
            print("      %-46s %d" % (k, v))
    print("=" * 72)
    print("engine floor: core 4.6 requested; 4.3 required by the shaders.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
