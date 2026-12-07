#!/usr/bin/env python3
"""texture_bw.py — texture fetch bandwidth on a *chosen* EGL device.

    python tools/texture_bw.py                 # every EGL device
    python tools/texture_bw.py --device 1      # one device
    python tools/texture_bw.py --side 2048 --iters 7 --json

Why this exists: `tools/precision_paths.py` and `tools/shader_paths.py` call
`moderngl.create_standalone_context(require=460)`, which is GLX-only and always
lands on the default device. On a host whose real GPU is below GL 4.6 that
means the probes silently measure llvmpipe and report nothing about the card —
and the engine, which requests a 4.6 core context, cannot run on the card at
all. This enumerates EGL devices, creates each one's own context at the highest
core version it grants, and measures the same metric the project uses:

    tex GB/s     texture bytes read per second (the raw fetch rate)
    weight GB/s  tex GB/s / bytes_per_weight — what decides whether a format
                 beats host RAM

The texture is 4096x4096 (67 MB as R32UI), far larger than any cache on the
cards this probe targets, so the number is a DRAM fetch rate, not a cache hit.
Warm-up is ~1.5 s because a cold card reads low with no error.

Two gotchas this tool already handles, recorded because they cost real time:
pass a plain int from `ctypes.addressof(buf)` as a GL pointer (a `c_void_p`
*instance* segfaults), and pair `GL_R32UI` with `GL_RED_INTEGER` — Mesa
segfaults on `GL_RGBA_INTEGER`.

Read-only apart from its own textures; stdlib ctypes only, Linux only.
"""

import ctypes
import json
import random
import sys
import time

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

GL_VERTEX_SHADER = 0x8B31
GL_FRAGMENT_SHADER = 0x8B30
GL_COMPILE_STATUS = 0x8B81
GL_LINK_STATUS = 0x8B82
GL_INFO_LOG_LENGTH = 0x8B84
GL_ARRAY_BUFFER = 0x8892
GL_STATIC_DRAW = 0x88E4
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_NEAREST = 0x2600
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_CLAMP_TO_EDGE = 0x812F
GL_R32UI = 0x8236
GL_RED_INTEGER = 0x8D94
GL_R32F = 0x8814
GL_RED = 0x1903
GL_UNSIGNED_INT = 0x1405
GL_RGBA8 = 0x8058
GL_RGBA = 0x1908
GL_UNSIGNED_BYTE = 0x1401
GL_FRAMEBUFFER = 0x8D40
GL_COLOR_ATTACHMENT0 = 0x8CE0
GL_FRAMEBUFFER_COMPLETE = 0x8CD5
GL_COLOR_BUFFER_BIT = 0x00004000
GL_TRIANGLES = 0x0004
GL_FLOAT = 0x1406
GL_VERSION = 0x1F02
GL_RENDERER = 0x1F01

VERT = """#version 330
in vec2 in_pos;
void main() { gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

# Q4: 8 nibbles per 32-bit word -> 0.5 bytes per weight
Q4_FRAG = """#version 330
uniform usampler2D w;
out vec4 o;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    uint word = texelFetch(w, p, 0).r;
    float acc = 0.0;
    for (int k = 0; k < 8; k++)
        acc += float((word >> (k * 4)) & 0xFu);
    o = vec4(acc);
}
"""

# fp32: 4 bytes per weight
FP32_FRAG = """#version 330
uniform sampler2D w;
out vec4 o;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    o = vec4(texelFetch(w, p, 0).r * 2.0);
}
"""

FORMATS = (
    # label, shader, internal format, source format, source type, bytes/weight
    ("Q4 R32UI", Q4_FRAG, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, 0.5),
    ("fp32 R32F", FP32_FRAG, GL_R32F, GL_RED, GL_FLOAT, 4.0),
)

CORE_VERSIONS = ((4, 6), (4, 5), (4, 3), (3, 3))


def bind(egl):
    P = egl.eglGetProcAddress
    P.restype = ctypes.c_void_p
    P.argtypes = [ctypes.c_char_p]

    def f(name, restype, argtypes):
        p = P(name)
        if not p:
            raise OSError("missing GL entry point %s" % name.decode())
        return ctypes.CFUNCTYPE(restype, *argtypes)(p)

    g = {}
    g["glCreateShader"] = f(b"glCreateShader", ctypes.c_uint, [ctypes.c_uint])
    g["glShaderSource"] = f(b"glShaderSource", None,
                            [ctypes.c_uint, ctypes.c_int,
                             ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p])
    g["glCompileShader"] = f(b"glCompileShader", None, [ctypes.c_uint])
    g["glGetShaderiv"] = f(b"glGetShaderiv", None,
                           [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)])
    g["glGetShaderInfoLog"] = f(b"glGetShaderInfoLog", None,
                                [ctypes.c_uint, ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_int), ctypes.c_char_p])
    g["glCreateProgram"] = f(b"glCreateProgram", ctypes.c_uint, [])
    g["glAttachShader"] = f(b"glAttachShader", None, [ctypes.c_uint, ctypes.c_uint])
    g["glLinkProgram"] = f(b"glLinkProgram", None, [ctypes.c_uint])
    g["glGetProgramiv"] = f(b"glGetProgramiv", None,
                            [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)])
    g["glGetProgramInfoLog"] = f(b"glGetProgramInfoLog", None,
                                 [ctypes.c_uint, ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_int), ctypes.c_char_p])
    g["glUseProgram"] = f(b"glUseProgram", None, [ctypes.c_uint])
    g["glGetUniformLocation"] = f(b"glGetUniformLocation", ctypes.c_int,
                                  [ctypes.c_uint, ctypes.c_char_p])
    g["glUniform1i"] = f(b"glUniform1i", None, [ctypes.c_int, ctypes.c_int])
    g["glGenTextures"] = f(b"glGenTextures", None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
    g["glBindTexture"] = f(b"glBindTexture", None, [ctypes.c_uint, ctypes.c_uint])
    g["glActiveTexture"] = f(b"glActiveTexture", None, [ctypes.c_uint])
    g["glTexParameteri"] = f(b"glTexParameteri", None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_int])
    g["glTexImage2D"] = f(b"glTexImage2D", None,
                          [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
    g["glGenFramebuffers"] = f(b"glGenFramebuffers", None,
                               [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
    g["glBindFramebuffer"] = f(b"glBindFramebuffer", None, [ctypes.c_uint, ctypes.c_uint])
    g["glFramebufferTexture2D"] = f(b"glFramebufferTexture2D", None,
                                    [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                     ctypes.c_uint, ctypes.c_int])
    g["glCheckFramebufferStatus"] = f(b"glCheckFramebufferStatus", ctypes.c_uint, [ctypes.c_uint])
    g["glGenVertexArrays"] = f(b"glGenVertexArrays", None,
                              [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
    g["glBindVertexArray"] = f(b"glBindVertexArray", None, [ctypes.c_uint])
    g["glGenBuffers"] = f(b"glGenBuffers", None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
    g["glBindBuffer"] = f(b"glBindBuffer", None, [ctypes.c_uint, ctypes.c_uint])
    g["glBufferData"] = f(b"glBufferData", None,
                          [ctypes.c_uint, ctypes.c_long, ctypes.c_void_p, ctypes.c_uint])
    g["glEnableVertexAttribArray"] = f(b"glEnableVertexAttribArray", None, [ctypes.c_uint])
    g["glVertexAttribPointer"] = f(b"glVertexAttribPointer", None,
                                   [ctypes.c_uint, ctypes.c_int, ctypes.c_uint,
                                    ctypes.c_int, ctypes.c_uint, ctypes.c_void_p])
    g["glViewport"] = f(b"glViewport", None, [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])
    g["glClearColor"] = f(b"glClearColor", None, [ctypes.c_float] * 4)
    g["glClear"] = f(b"glClear", None, [ctypes.c_uint])
    g["glDrawArrays"] = f(b"glDrawArrays", None, [ctypes.c_uint, ctypes.c_int, ctypes.c_int])
    g["glFinish"] = f(b"glFinish", None, [])
    g["glGetString"] = f(b"glGetString", ctypes.c_char_p, [ctypes.c_uint])
    return g


def compile_shader(g, kind, src):
    sh = g["glCreateShader"](kind)
    buf = ctypes.c_char_p(src.encode())
    g["glShaderSource"](sh, 1, ctypes.byref(buf), None)
    g["glCompileShader"](sh)
    ok = ctypes.c_int(0)
    g["glGetShaderiv"](sh, GL_COMPILE_STATUS, ctypes.byref(ok))
    if not ok.value:
        n = ctypes.c_int(0)
        g["glGetShaderiv"](sh, GL_INFO_LOG_LENGTH, ctypes.byref(n))
        log = ctypes.create_string_buffer(max(n.value, 1))
        g["glGetShaderInfoLog"](sh, n.value, None, log)
        raise OSError("shader compile failed:\n%s" % log.value.decode("utf-8", "replace"))
    return sh


def make_program(g, frag_src):
    prog = g["glCreateProgram"]()
    g["glAttachShader"](prog, compile_shader(g, GL_VERTEX_SHADER, VERT))
    g["glAttachShader"](prog, compile_shader(g, GL_FRAGMENT_SHADER, frag_src))
    g["glLinkProgram"](prog)
    ok = ctypes.c_int(0)
    g["glGetProgramiv"](prog, GL_LINK_STATUS, ctypes.byref(ok))
    if not ok.value:
        n = ctypes.c_int(0)
        g["glGetProgramiv"](prog, GL_INFO_LOG_LENGTH, ctypes.byref(n))
        log = ctypes.create_string_buffer(max(n.value, 1))
        g["glGetProgramInfoLog"](prog, n.value, None, log)
        raise OSError("program link failed:\n%s" % log.value.decode("utf-8", "replace"))
    return prog


def weight_buffer(g, side, internal, srctype):
    """side*side texels of the given type; contents do not affect bandwidth."""
    n = side * side
    if internal == GL_R32UI:
        buf = (ctypes.c_uint32 * n)()
        for i in range(0, n, 1024):
            buf[i] = random.getrandbits(32)
    else:
        buf = (ctypes.c_float * n)()
        for i in range(0, n, 1024):
            buf[i] = random.random()
    return buf, n * 4


def measure(egl, b, index, device, side, iters):
    """Run both formats on one EGL device; return a record."""
    rec = {"index": index}
    display = b["get_platform_display"](EGL_PLATFORM_DEVICE_EXT, device, None)
    major, minor = ctypes.c_int(), ctypes.c_int()
    if not display or not egl.eglInitialize(display, ctypes.byref(major), ctypes.byref(minor)):
        rec["error"] = "eglInitialize failed"
        return rec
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
        rec["error"] = "no core profile context granted"
        return rec

    g = bind(egl)
    rec["gl_version"] = (g["glGetString"](GL_VERSION) or b"").decode("utf-8", "replace")
    rec["gl_renderer"] = (g["glGetString"](GL_RENDERER) or b"").decode("utf-8", "replace")

    # one big triangle over a side*side target
    vbo = ctypes.c_uint(0)
    g["glGenBuffers"](1, ctypes.byref(vbo))
    g["glBindBuffer"](GL_ARRAY_BUFFER, vbo)
    verts = (ctypes.c_float * 6)(-1.0, -1.0, 3.0, -1.0, -1.0, 3.0)
    g["glBufferData"](GL_ARRAY_BUFFER, ctypes.sizeof(verts), verts, GL_STATIC_DRAW)
    vao = ctypes.c_uint(0)
    g["glGenVertexArrays"](1, ctypes.byref(vao))
    g["glBindVertexArray"](vao)
    g["glEnableVertexAttribArray"](0)
    g["glVertexAttribPointer"](0, 2, GL_FLOAT, 0, 0, None)

    tgt = ctypes.c_uint(0)
    g["glGenTextures"](1, ctypes.byref(tgt))
    g["glBindTexture"](GL_TEXTURE_2D, tgt)
    g["glTexParameteri"](GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    g["glTexParameteri"](GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    g["glTexImage2D"](GL_TEXTURE_2D, 0, GL_RGBA8, side, side, 0,
                      GL_RGBA, GL_UNSIGNED_BYTE, None)
    fbo = ctypes.c_uint(0)
    g["glGenFramebuffers"](1, ctypes.byref(fbo))
    g["glBindFramebuffer"](GL_FRAMEBUFFER, fbo)
    g["glFramebufferTexture2D"](GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tgt, 0)
    if g["glCheckFramebufferStatus"](GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
        rec["error"] = "framebuffer incomplete"
        return rec
    g["glViewport"](0, 0, side, side)

    rows = []
    for label, src, internal, srcfmt, srctype, bpw in FORMATS:
        try:
            prog = make_program(g, src)
        except OSError as exc:
            rows.append({"format": label, "error": str(exc)})
            continue
        g["glUseProgram"](prog)
        g["glUniform1i"](g["glGetUniformLocation"](prog, b"w"), 0)

        data, nbytes = weight_buffer(g, side, internal, srctype)
        tex = ctypes.c_uint(0)
        g["glGenTextures"](1, ctypes.byref(tex))
        g["glBindTexture"](GL_TEXTURE_2D, tex)
        g["glTexParameteri"](GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        g["glTexParameteri"](GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        g["glTexParameteri"](GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        g["glTexParameteri"](GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        g["glTexImage2D"](GL_TEXTURE_2D, 0, internal, side, side, 0,
                          srcfmt, srctype, ctypes.addressof(data))
        g["glActiveTexture"](GL_TEXTURE0)
        g["glBindTexture"](GL_TEXTURE_2D, tex)

        def go():
            g["glClearColor"](0.0, 0.0, 0.0, 1.0)
            g["glClear"](GL_COLOR_BUFFER_BIT)
            g["glDrawArrays"](GL_TRIANGLES, 0, 3)
            g["glFinish"]()

        t_warm = time.perf_counter()
        while time.perf_counter() - t_warm < 1.5:
            go()
        best = float("inf")
        for _ in range(iters):
            t0 = time.perf_counter()
            go()
            best = min(best, time.perf_counter() - t0)
        tex_gb = nbytes / best / 1e9
        rows.append({
            "format": label, "bytes_per_weight": bpw, "stored_mb": round(nbytes / 1e6, 1),
            "tex_gb_s": round(tex_gb, 3), "weight_gb_s": round(tex_gb / bpw, 3),
        })
    rec["formats"] = rows
    egl.eglMakeCurrent(display, None, None, None)
    return rec


def main():
    args = sys.argv[1:]
    as_json = "--json" in args
    device = None
    side = 4096
    iters = 5
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--device":
            device = int(args[i + 1]); i += 2
        elif a == "--side":
            side = int(args[i + 1]); i += 2
        elif a == "--iters":
            iters = int(args[i + 1]); i += 2
        elif a == "--json":
            i += 1
        else:
            print("unknown argument: %s" % a); return 2

    try:
        egl = ctypes.CDLL("libEGL.so.1")
    except OSError as exc:
        print("libEGL.so.1: %s" % exc)
        return 1
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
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

    P = egl.eglGetProcAddress
    b = {
        "get_platform_display": ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)(P(b"eglGetPlatformDisplayEXT")),
        "query_devices": ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))(P(b"eglQueryDevicesEXT")),
    }
    if not b["get_platform_display"] or not b["query_devices"]:
        print("this EGL lacks EGL_EXT_device_enumeration / EGL_EXT_platform_device")
        return 1

    n = ctypes.c_int(0)
    b["query_devices"](0, None, ctypes.byref(n))
    devices = (ctypes.c_void_p * max(n.value, 1))()
    b["query_devices"](n.value, devices, ctypes.byref(n))
    if device is not None and device >= n.value:
        print("only %d EGL devices; index %d does not exist" % (n.value, device))
        return 2

    idxs = [device] if device is not None else list(range(n.value))
    recs = [measure(egl, b, k, devices[k], side, iters) for k in idxs]

    if as_json:
        print(json.dumps({"side": side, "iters": iters, "devices": recs}, indent=2, sort_keys=True))
        return 0

    print("=== texture fetch bandwidth (tools/texture_bw.py) ===")
    print("texture %dx%d, warmed ~1.5 s, best of %d" % (side, side, iters))
    for r in recs:
        print("-" * 60)
        if r.get("error"):
            print("device %d: %s" % (r["index"], r["error"]))
            continue
        print("device %d  GL %s  core %s  %s"
              % (r["index"], r["gl_version"], r.get("gl_core", "?"), r["gl_renderer"]))
        for row in r["formats"]:
            if row.get("error"):
                print("  %-12s ERROR %s" % (row["format"], row["error"]))
                continue
            print("  %-12s %7.2f tex GB/s   %5.1f MB stored   %.1f B/weight -> %7.2f weight GB/s"
                  % (row["format"], row["tex_gb_s"], row["stored_mb"],
                     row["bytes_per_weight"], row["weight_gb_s"]))
    print("-" * 60)
    print("tex GB/s is the raw fetch rate; weight GB/s = tex / bytes_per_weight is")
    print("what decides whether a format beats host RAM (neuroware bandwidth).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
