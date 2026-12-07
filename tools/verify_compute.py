"""Verify the GL compute Q4 GEMV actually computes the right thing."""
import moderngl
import numpy as np

NROWS, NCOLS = 64, 8192
WORDS = NROWS * (NCOLS // 8)
weights = np.random.randint(0, 2**32, size=WORDS, dtype=np.uint32)
x = np.random.randn(NCOLS).astype(np.float32)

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

ctx = moderngl.create_standalone_context(require=460)
w_buf = ctx.buffer(weights.tobytes())
x_buf = ctx.buffer(x.tobytes())
o_buf = ctx.buffer(np.zeros(NROWS, dtype=np.float32).tobytes())
cs = ctx.compute_shader(COMPUTE)
cs["ncols"].value = NCOLS
w_buf.bind_to_storage_buffer(0)
x_buf.bind_to_storage_buffer(1)
o_buf.bind_to_storage_buffer(2)
cs.run(NROWS, 1, 1)
ctx.finish()
got = np.frombuffer(o_buf.read(), dtype=np.float32)

# reference: unpack 8 nibbles per word
ref = np.zeros(NROWS, dtype=np.float32)
w = weights.reshape(NROWS, NCOLS // 8)
for r in range(NROWS):
    acc = 0.0
    for i in range(NCOLS // 8):
        word = int(w[r, i])
        for k in range(8):
            acc += ((word >> (k * 4)) & 0xF) * x[i * 8 + k]
    ref[r] = acc

err = np.max(np.abs(got - ref))
print(f"rows {NROWS} cols {NCOLS} | max abs error {err:.6g} | first row got {got[0]:.3f} ref {ref[0]:.3f}")
print("MATCH" if err < 1e-2 else "MISMATCH")
