#include "src/kernels/rocm/activation/swiglu.hpp"
namespace gufo::hip::activation {
// The source stride can span adjacent gate and up rows in a packed projection.
// Separate destinations let a following projection consume F16/BF16 directly.
static __global__ void SwiGluRows(const float* gate, const float* up,
                                  float* out, hip_bfloat16* bf16, __half* half,
                                  size_t width, size_t input_stride) {
  const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= width)
    return;
  const size_t src = blockIdx.y * input_stride + col;
  const size_t dst = blockIdx.y * width + col;
  // AR and verification rows share this one expression (SiLU-gated up).
  const float y = SiluF(gate[src], up[src]);
  if (out)
    out[dst] = y;
  if (bf16)
    bf16[dst] = hip_bfloat16(y);
  if (half)
    half[dst] = __float2half_rn(y);
}

void SwiGlu(const float* gate, const float* up, float* out, hip_bfloat16* bf16,
            size_t rows, size_t width, size_t input_stride, hipStream_t stream,
            __half* half) {
  if (rows && width)
    SwiGluRows<<<dim3((width + 255) / 256, rows), 256, 0, stream>>>(
        gate, up, out, bf16, half, width, input_stride);
}
}  // namespace gufo::hip::activation
