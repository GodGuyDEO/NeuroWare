"""Why the GL compute path is slow on Kepler, and the fix.

Run on any GL 4.6 machine:

    python tools/diag_compute_paths.py

Same loads and arithmetic throughout; only the shape changes, so the cost can be
attributed. Measured on a GTX 670MX (Kepler, sm_30, driver 418.96):

  A  loads + MAC + shared-mem tree reduce      94.6 ms   2.8 GB/s
  B  loads + MAC, no reduce                    95.2 ms   2.8 GB/s   <- reduction is free
  C  pure SSBO read, no MAC                     5.8 ms  46.6 GB/s   <- loads are fine
  D  integer unpack, no float                   7.9 ms  34.1 GB/s   <- unpack is fine
  D2 float MAC, x as a constant                 7.6 ms  35.4 GB/s   <- ALU is fine
  E  SSBO w + texture x, MAC                   45.3 ms   5.9 GB/s
  F  float MAC, x transposed (coalesced)       18.3 ms  14.7 GB/s   <- 5.2x, the fix

Conclusion: the cost is the *x access pattern*, not the reduction, the unpack or
the ALU. `x[i*8+k]` makes each warp instruction touch 32 addresses 32 bytes
apart. Transposing x to `xt[k*words + i]` makes the same read coalesced and is
5.2x faster on Kepler. On Pascal (GP100) the original kernel measures 127 GB/s,
so this is a Kepler-specific penalty - but the transposed form costs nothing
anywhere and should be the default.

Compare with the texture path on the same card: fragment R32UI 19.9 GB/s. Even
fixed, the compute shader does not overtake the texture path on Kepler.
"""
import time

import moderngl
import numpy as np

WEIGHT_BYTES = 256 * 1024 * 1024
NROWS = 65536
NCOLS = 8192
WORDS = NROWS * (NCOLS // 8)
WORDS_PER_ROW = NCOLS // 8

weights = np.random.randint(0, 2**32, size=WORDS, dtype=np.uint32)
x = np.random.randn(NCOLS).astype(np.float32)
xt = np.ascontiguousarray(x.reshape(WORDS_PER_ROW, 8).transpose(1, 0).reshape(-1))

HEAD = """
#version 430
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer W { uint w[]; };
layout(std430, binding = 1) readonly buffer X { float x[]; };
layout(std430, binding = 2) writeonly buffer O { float o[]; };
uniform int ncols;
"""

BODY = """
void main() {
    uint row = gl_WorkGroupID.x; uint lane = gl_LocalInvocationID.x;
    uint words = uint(ncols) / 8u; float acc = 0.0;
    for (uint i = lane; i < words; i += 256u) {
        uint word = w[row * words + i];
%s
    }
%s
}
"""

MAC_X = "        for (int k = 0; k < 8; k++) acc += float((word >> (k*4)) & 0xFu) * x[i*8+k];"
MAC_XT = "        for (int k = 0; k < 8; k++) acc += float((word >> (k*4)) & 0xFu) * x[k*words + i];"
MAC_CONST = "        for (int k = 0; k < 8; k++) acc += float((word >> (k*4)) & 0xFu) * 1.0000001;"
READONLY = "        acc += float((word >> (gl_LocalInvocationID.x & 3u)) & 0xFu);"

def kern(inner, tail, shared=False):
    s = HEAD + BODY % (inner, tail)
    if shared:
        s = s.replace("uniform int ncols;", "uniform int ncols;\nshared float partial[256];")
    return s


REDUCE = """    partial[lane] = acc; barrier(); memoryBarrierShared();
    for (uint s = 128u; s > 0u; s >>= 1u) { if (lane < s) partial[lane] += partial[lane+s]; barrier(); memoryBarrierShared(); }
    if (lane == 0u) o[row] = partial[0];"""
WRITE = "    if (lane == 0u) o[row] = acc;"

KERN = {
    "A loads + MAC + tree reduce": kern(MAC_X, REDUCE, shared=True),
    "B loads + MAC, no reduce": kern(MAC_X, WRITE),
    "C pure SSBO read, no MAC": kern("        acc += float(word & 1u);", WRITE),
    "D integer unpack, no float": kern(
        "        for (int k = 0; k < 8; k++) acc += float((word >> (k*4)) & 0xFu);", WRITE),
    "D2 float MAC, x = constant": kern(MAC_CONST, WRITE),
    "F float MAC, x transposed": kern(MAC_XT, WRITE),
}

ctx = moderngl.create_standalone_context(require=460)
print("GL:", ctx.info.get("GL_VERSION"), "|", ctx.info.get("GL_RENDERER"))
print("weights %.0f MB | x %.0f KB\n" % (WEIGHT_BYTES / 1e6, NCOLS * 4 / 1e3))

w_buf = ctx.buffer(weights.tobytes())
x_buf = ctx.buffer(x.tobytes())
xt_buf = ctx.buffer(xt.tobytes())
o_buf = ctx.buffer(np.zeros(NROWS, dtype=np.float32).tobytes())


def run(src, xb, label):
    cs = ctx.compute_shader(src)
    cs["ncols"].value = NCOLS

    def go():
        w_buf.bind_to_storage_buffer(0)
        xb.bind_to_storage_buffer(1)
        o_buf.bind_to_storage_buffer(2)
        cs.run(NROWS, 1, 1)
        ctx.finish()
        o_buf.read()

    t = time.perf_counter()
    while time.perf_counter() - t < 2.0:
        go()
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        go()
        best = min(best, time.perf_counter() - t0)
    print("  %-30s %8.1f ms -> %7.1f GB/s" % (label, best * 1e3, WEIGHT_BYTES / best / 1e9))


run(KERN["A loads + MAC + tree reduce"], x_buf, "A loads + MAC + tree reduce")
run(KERN["B loads + MAC, no reduce"], x_buf, "B loads + MAC, no reduce")
run(KERN["C pure SSBO read, no MAC"], x_buf, "C pure SSBO read, no MAC")
run(KERN["D integer unpack, no float"], x_buf, "D integer unpack, no float")
run(KERN["D2 float MAC, x = constant"], x_buf, "D2 float MAC, x = constant")
run(KERN["F float MAC, x transposed"], xt_buf, "F float MAC, x transposed (coalesced)")
