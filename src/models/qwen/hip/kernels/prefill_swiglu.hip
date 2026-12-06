#if defined(ENGINE_ENABLE_HIP)
#include "src/kernels/rocm/activation/swiglu.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"

namespace gufo::hip {
void LaunchBatchedSwiGLUActivation(const float* gate, const float* up,
                                   float* out, void* bf16, size_t count,
                                   hipStream_t stream) {
  activation::SwiGlu(gate, up, out, static_cast<hip_bfloat16*>(bf16), 1, count,
                     count, stream);
}
void LaunchPackedSwiGLUActivation(const float* gate_up, float* out, size_t rows,
                                  size_t width, hipStream_t stream) {
  if (rows && width)
    activation::SwiGlu(gate_up, gate_up + width, out, nullptr, rows, width,
                       2 * width, stream);
}
}  // namespace gufo::hip
#endif
