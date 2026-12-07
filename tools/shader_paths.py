"""Shader-path head-to-head: fragment/texture vs GL compute vs OpenCL.

Same weight traffic on every path (256 MB of Q4 weights, working set far above
the GP100's 4 MB L2), each kernel unpacking nibbles and multiplying, each
writing back a result so the compiler cannot elide the loads.
"""
import time

import moderngl
import numpy as np

WEIGHT_BYTES = 256 * 1024 * 1024
NROWS = 65536
NCOLS = 8192                      # 8 weights per u32 -> 1024 words per row
WORDS = NROWS * (NCOLS // 8)
SIDE = 8192                       # 8192*8192*4 = 256 MB

print("moderngl", getattr(moderngl, "__version__", "?"))

weights = np.random.randint(0, 2**32, size=WORDS, dtype=np.uint32)
x = np.random.randn(NCOLS).astype(np.float32)
print(f"weights {weights.nbytes/1e6:.0f} MB | x {x.nbytes/1e3:.0f} KB")

VERT = "#version 330\nin vec2 in_pos;\nvoid main() { gl_Position = vec4(in_pos, 0.0, 1.0); }"

FRAG_R32UI = """
#version 330
uniform usampler2D w;
uniform sampler2D x;
out vec4 o;
void main() {
    ivec2 p = ivec2(int(gl_FragCoord.x), int(gl_FragCoord.y));
    uint word = texelFetch(w, p, 0).r;
    float acc = 0.0;
    for (int k = 0; k < 8; k++)
        acc += float((word >> (k * 4)) & 0xFu) * texelFetch(x, ivec2(p.x * 8 + k, 0), 0).r;
    o = vec4(acc);
}
"""

FRAG_RGBA32UI = """
#version 330
uniform usampler2D w;
uniform sampler2D x;
out vec4 o;
void main() {
    ivec2 p = ivec2(int(gl_FragCoord.x), int(gl_FragCoord.y));
    uvec4 word = texelFetch(w, p, 0);
    float acc = 0.0;
    for (int c = 0; c < 4; c++) {
        uint wd = word[c];
        for (int k = 0; k < 8; k++)
            acc += float((wd >> (k * 4)) & 0xFu) * texelFetch(x, ivec2((p.x * 4 + c) * 8 + k, 0), 0).r;
    }
    o = vec4(acc);
}
"""

COMPUTE = """
#version 430
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer W { uint w[]; };
layout(std430, binding = 1) readonly buffer X { float x[]; };
layout(std430, binding = 2) writeonly buffer O { float o[]; };
uniform int ncols;
shared float partial[256];
void main() {
    uint row = gl_WorkGroupID.x;
    uint lane = gl_LocalInvocationID.x;
    uint words = uint(ncols) / 8u;
    float acc = 0.0;
    // consecutive lanes read consecutive words -> coalesced
    for (uint i = lane; i < words; i += 256u) {
        uint word = w[row * words + i];
        for (int k = 0; k < 8; k++)
            acc += float((word >> (k * 4)) & 0xFu) * x[i * 8 + k];
    }
    partial[lane] = acc;
    barrier();
    memoryBarrierShared();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) partial[lane] += partial[lane + s];
        barrier();
        memoryBarrierShared();
    }
    if (lane == 0u) o[row] = partial[0];
}
"""


def timed(fn, runs=5, warm_s=2.0):
    # Warm the device before timing. One render is not enough: on an idle GPU the
    # clocks have not ramped, and the first invocation measured ~10x low
    # (see docs/shader-paths.md). This is clock ramp, not shader compilation.
    t_warm = time.perf_counter()
    while time.perf_counter() - t_warm < warm_s:
        fn()
    best = float("inf")
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def frag_path(ctx, source, shape, channels):
    """shape x channels uint32 texels; total weight bytes is the same for both."""
    count = shape[0] * shape[1] * channels
    data = weights[:count].tobytes()
    w_tex = ctx.texture(shape, channels, data, dtype="u4")
    x_len = shape[0] * channels * 8
    x_tex = ctx.texture((x_len, 1), 1,
                        np.random.randn(x_len).astype(np.float32).tobytes(), dtype="f4")
    target = ctx.texture(shape, 1)
    fbo = ctx.framebuffer([target])
    prog = ctx.program(vertex_shader=VERT, fragment_shader=source)
    quad = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], dtype=np.float32).tobytes())
    vao = ctx.simple_vertex_array(prog, quad, "in_pos")
    prog["w"].value = 0
    prog["x"].value = 1

    def run():
        fbo.use()
        w_tex.use(location=0)
        x_tex.use(location=1)
        vao.render()
        ctx.finish()

    sec = timed(run)
    read = count * 4
    write = shape[0] * shape[1] * 4
    return read, write, sec


def compute_path(ctx):
    w_buf = ctx.buffer(weights.tobytes())
    x_buf = ctx.buffer(x.tobytes())
    o_buf = ctx.buffer(zeros := np.zeros(NROWS, dtype=np.float32).tobytes())
    cs = ctx.compute_shader(COMPUTE)
    cs["ncols"].value = NCOLS
    w_buf.bind_to_storage_buffer(0)
    x_buf.bind_to_storage_buffer(1)
    o_buf.bind_to_storage_buffer(2)

    def run():
        w_buf.bind_to_storage_buffer(0)
        x_buf.bind_to_storage_buffer(1)
        o_buf.bind_to_storage_buffer(2)
        cs.run(NROWS, 1, 1)
        ctx.finish()
        o_buf.read()  # force the result to be produced

    sec = timed(run)
    return weights.nbytes, o_buf.size, sec


ctx = moderngl.create_standalone_context(require=460)
print("GL:", ctx.info.get("GL_VERSION"), "|", ctx.info.get("GL_RENDERER"))

for name, source, shape, channels in (
        ("fragment R32UI", FRAG_R32UI, (SIDE, SIDE), 1),
        ("fragment RGBA32UI", FRAG_RGBA32UI, (SIDE // 2, SIDE // 2), 4)):
    read, write, sec = frag_path(ctx, source, shape, channels)
    print(f"  {name:22s} read {read/1e6:6.0f} MB + write {write/1e6:6.0f} MB "
          f"in {sec*1e3:8.1f} ms -> {read/sec/1e9:7.1f} GB/s read")

try:
    read, write, sec = compute_path(ctx)
    print(f"  {'GL compute SSBO':22s} read {read/1e6:6.0f} MB + write {write/1e3:6.0f} KB "
          f"in {sec*1e3:8.1f} ms -> {read/sec/1e9:7.1f} GB/s read")
except Exception as exc:
    print("  GL compute FAILED:", type(exc).__name__, exc)

try:
    import pyopencl as cl
    plat = cl.get_platforms()[0]
    dev = plat.get_devices()[0]
    c = cl.Context([dev])
    q = cl.CommandQueue(c)
    src = """
__kernel void q4(__global const uint *w, __global const float *x, __global float *o,
                 const int ncols) {
    int row = get_global_id(0);
    float acc = 0.0f;
    for (int i = 0; i < ncols; i += 8) {
        uint word = w[row * (ncols/8) + i/8];
        for (int k = 0; k < 8; k++)
            acc += (float)((word >> (k*4)) & 0xFu) * x[i+k];
    }
    o[row] = acc;
}
"""
    prg = cl.Program(c, src).build()
    w_b = cl.Buffer(c, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=weights)
    x_b = cl.Buffer(c, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=x)
    o_b = cl.Buffer(c, cl.mem_flags.WRITE_ONLY, NROWS * 4)

    out = np.empty(NROWS, dtype=np.float32)

    def run():
        prg.q4(q, (NROWS,), (256,), w_b, x_b, o_b, np.int32(NCOLS))
        q.finish()
        cl.enqueue_copy(q, out, o_b)

    sec = timed(run)
    print(f"  {'OpenCL uint SSBO':22s} read {weights.nbytes/1e6:6.0f} MB + write {NROWS*4/1e3:6.0f} KB "
          f"in {sec*1e3:8.1f} ms -> {weights.nbytes/sec/1e9:7.1f} GB/s read")
except Exception as exc:
    print("  OpenCL FAILED:", type(exc).__name__, exc)
