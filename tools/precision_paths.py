"""Precision/format paths: fp32 vs fp16 vs fp8 vs int8 vs Q4, texture AND compute.

    python tools/precision_paths.py

Same weight count for every format, so the comparison is apples to apples. Two
rates are reported:

  tex GB/s     texture bytes read per second - the raw fetch rate
  weight GB/s  tex_gb_s / bytes_per_weight - how fast the *weights* stream,
               which is what decides whether a format beats host RAM

The second is the number that matters. A format that is 8x denser can afford a
much slower fetch and still stream weights faster; comparing tex GB/s to host
RAM without dividing by bytes_per_weight gets that wrong.

No card in this fleet has native FP8 (that is Hopper/Ada), so FP8 is measured as
a packed format decoded in-shader, exactly as it would have to be used.
"""
import time

import moderngl
import numpy as np

SIDE = 4096
TEXELS = SIDE * SIDE

VERT = "#version 330\nin vec2 in_pos;\nvoid main() { gl_Position = vec4(in_pos, 0.0, 1.0); }"

# ---- fragment (texture) kernels -------------------------------------------

HEAD_FRAG = "#version 330\nuniform usampler2D w;\nuniform sampler2D x;\nout vec4 o;\n"

FP32_FRAG = HEAD_FRAG + """
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    o = vec4(texelFetch(w, p, 0).r * texelFetch(x, ivec2(p.x, 0), 0).r);
}
"""

FP16_FRAG = HEAD_FRAG + """
uint half_to_float_bits(uint h) {
    uint s = (h & 0x8000u) << 16u;
    uint e = (h >> 10) & 0x1Fu;
    uint m = h & 0x3FFu;
    uint r = e == 0u ? (m != 0u ? 0u : 0u)
           : e == 31u ? (0x7F800000u | (m << 13))
           : ((e + 112u) << 23) | (m << 13);
    return s | r;
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    uvec2 h = texelFetch(w, p, 0).rg;
    float w0 = uintBitsToFloat(half_to_float_bits(h.x));
    float w1 = uintBitsToFloat(half_to_float_bits(h.y));
    float x0 = texelFetch(x, ivec2(p.x * 2, 0), 0).r;
    float x1 = texelFetch(x, ivec2(p.x * 2 + 1, 0), 0).r;
    o = vec4(w0 * x0 + w1 * x1);
}
"""

FP8_FRAG = HEAD_FRAG + """
// E4M3: 1 sign, 4 exponent, 3 mantissa. Decode to fp32.
uint fp8_to_float_bits(uint b) {
    uint s = (b & 0x80u) << 24u;
    uint e = (b >> 3) & 0x0Fu;
    uint m = b & 0x7u;
    if (e == 0u)  return s | (m != 0u ? 0u : 0u);      // subnormal -> ~0
    if (e == 15u) return s | 0x7F800000u;             // inf/nan
    return s | ((e + 120u) << 23) | (m << 20);
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    uint word = texelFetch(w, p, 0).r;
    float acc = 0.0;
    for (int i = 0; i < 4; i++) {
        float wv = uintBitsToFloat(fp8_to_float_bits((word >> (i * 8)) & 0xFFu));
        float xv = texelFetch(x, ivec2(p.x * 4 + i, 0), 0).r;
        acc += wv * xv;
    }
    o = vec4(acc);
}
"""

I8_FRAG = HEAD_FRAG + """
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    uvec4 b = texelFetch(w, p, 0);
    float acc = 0.0;
    for (int i = 0; i < 4; i++) {
        float wv = float(float(int(b[i]) - 128));
        float xv = texelFetch(x, ivec2(p.x * 4 + i, 0), 0).r;
        acc += wv * xv;
    }
    o = vec4(acc);
}
"""

Q4_FRAG = HEAD_FRAG + """
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    uint word = texelFetch(w, p, 0).r;
    float acc = 0.0;
    for (int k = 0; k < 8; k++) {
        float wv = float((word >> (k * 4)) & 0xFu);
        float xv = texelFetch(x, ivec2(p.x * 8 + k, 0), 0).r;
        acc += wv * xv;
    }
    o = vec4(acc);
}
"""

FP16_NATIVE_FRAG = "#version 330\nuniform sampler2D w;\nuniform sampler2D x;\nout vec4 o;\n" + """
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    o = vec4(texelFetch(w, p, 0).r * texelFetch(x, ivec2(p.x, 0), 0).r);
}
"""

# ---- compute kernels -------------------------------------------------------

HEAD_CS = """
#version 430
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer W { uint w[]; };
layout(std430, binding = 1) readonly buffer X { float x[]; };
layout(std430, binding = 2) writeonly buffer O { float o[]; };
uniform int nwords;
"""

# x is transposed: x[k*nwords + i] so consecutive lanes read consecutive floats.
CS = {
    "fp32": ("""
    uint i = lane + 256u * it;
    acc += uintBitsToFloat(w[i]) * x[i];""", 1),
    "fp16": ("""
    uint i = lane + 256u * it;
    uvec2 h = uvec2(w[i] & 0xFFFFu, w[i] >> 16u);
    for (int c = 0; c < 2; c++) {
        uint b = h[c];
        uint s = (b & 0x8000u) << 16u; uint e = (b >> 10) & 0x1Fu; uint m = b & 0x3FFu;
        uint r = e == 0u ? 0u : e == 31u ? 0x7F800000u : ((e + 112u) << 23) | (m << 13);
        acc += uintBitsToFloat(s | r) * x[c * nwords + i];
    }""", 2),
    "fp8": ("""
    uint i = lane + 256u * it;
    for (int c = 0; c < 4; c++) {
        uint b = (w[i] >> (c * 8)) & 0xFFu;
        uint s = (b & 0x80u) << 24u; uint e = (b >> 3) & 0x0Fu; uint m = b & 0x7u;
        uint r = e == 0u ? 0u : e == 15u ? 0x7F800000u : ((e + 120u) << 23) | (m << 20);
        acc += uintBitsToFloat(s | r) * x[c * nwords + i];
    }""", 4),
    "int8": ("""
    uint i = lane + 256u * it;
    for (int c = 0; c < 4; c++) {
        float wv = float(int((w[i] >> (c * 8)) & 0xFFu) - 128);
        acc += wv * x[c * nwords + i];
    }""", 4),
    "Q4": ("""
    uint i = lane + 256u * it;
    for (int k = 0; k < 8; k++)
        acc += float((w[i] >> (k * 4)) & 0xFu) * x[k * nwords + i];""", 8),
}


def cs_source(body):
    return HEAD_CS + """
void main() {
    uint row = gl_WorkGroupID.x; uint lane = gl_LocalInvocationID.x;
    float acc = 0.0;
    for (uint it = 0; it < uint(nwords); it += 256u) {
%s
    }
    if (lane == 0u) o[row] = acc;
}
""" % body


ctx = moderngl.create_standalone_context(require=460)
print("GL:", ctx.info.get("GL_VERSION"), "|", ctx.info.get("GL_RENDERER"))


def timed(fn, warm_s=1.5):
    t = time.perf_counter()
    while time.perf_counter() - t < warm_s:
        fn()
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def frag(name, src, channels, bpw, per, dtype, count=TEXELS):
    n = count * channels
    if dtype == "f2":
        w = np.random.randn(n).astype(np.float16)
    elif dtype == "u1":
        w = np.random.randint(0, 256, n, dtype=np.uint8)
    else:
        w = np.random.randint(0, 2**32, n, dtype=np.uint64).astype(np.uint32)
    wt = ctx.texture((SIDE, SIDE), channels, w.tobytes(), dtype=dtype)
    nxc = count * per
    xt = ctx.texture((nxc, 1), 1, np.random.randn(nxc).astype(np.float32).tobytes(), dtype="f4")
    tgt = ctx.texture((SIDE, SIDE), 1)
    fbo = ctx.framebuffer([tgt])
    prog = ctx.program(vertex_shader=VERT, fragment_shader=src)
    quad = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], dtype=np.float32).tobytes())
    vao = ctx.simple_vertex_array(prog, quad, "in_pos")
    wt.use(location=0)
    xt.use(location=1)

    def go():
        fbo.use(); wt.use(location=0); xt.use(location=1); vao.render(); ctx.finish()

    sec = timed(go)
    tex_gb = w.nbytes / sec / 1e9
    print(f"  tex   {name:22s} {tex_gb:7.1f} tex GB/s   {w.nbytes/1e6:5.0f} MB stored  "
          f"{bpw:4.1f} B/weight -> {tex_gb/bpw:7.1f} weight GB/s")


def comp(name, key, bpw, words, nrows=65536):
    body, per = CS[key]
    src = cs_source(body)
    nwords = words // nrows
    w = np.random.randint(0, 2**32, nrows * nwords, dtype=np.uint64).astype(np.uint32)
    # transposed x: x[c*nwords + i]
    x = np.random.randn(per * nrows * nwords).astype(np.float32)
    o = np.zeros(nrows, dtype=np.float32)
    wb = ctx.buffer(w.tobytes()); xb = ctx.buffer(x.tobytes()); ob = ctx.buffer(o.tobytes())
    cs = ctx.compute_shader(src)
    cs["nwords"].value = nwords

    def go():
        wb.bind_to_storage_buffer(0); xb.bind_to_storage_buffer(1); ob.bind_to_storage_buffer(2)
        cs.run(nrows, 1, 1); ctx.finish(); ob.read()

    sec = timed(go)
    tex_gb = (w.nbytes) / sec / 1e9
    print(f"  comp  {name:22s} {tex_gb:7.1f} tex GB/s   {bpw:4.1f} B/weight  -> {tex_gb/bpw:7.1f} weight GB/s")


print("\n--- texture (fragment) paths, %d texels ---" % TEXELS)
frag("fp32 R32F", FP32_FRAG, 1, 4.0, 1, "f4")
frag("fp16 native R16F", FP16_NATIVE_FRAG, 1, 2.0, 1, "f2")
frag("fp16 packed R32UI", FP16_FRAG, 1, 2.0, 2, "u4")
frag("fp8 e4m3 packed", FP8_FRAG, 1, 1.0, 4, "u4")
frag("int8 RGBA8UI", I8_FRAG, 4, 1.0, 4, "u1")
frag("Q4 R32UI", Q4_FRAG, 1, 0.5, 8, "u4")

print("\n--- compute (shader) paths, same weight count (67.1 M weights) ---")
comp("fp32", "fp32", 4.0, 64 * 1024 * 1024)
comp("fp16 packed", "fp16", 2.0, 32 * 1024 * 1024)
comp("fp8 e4m3 packed", "fp8", 1.0, 16 * 1024 * 1024)
comp("int8", "int8", 1.0, 16 * 1024 * 1024)
comp("Q4", "Q4", 0.5, 8 * 1024 * 1024)
