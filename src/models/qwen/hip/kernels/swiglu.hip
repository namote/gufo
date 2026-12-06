#if defined(ENGINE_ENABLE_HIP)
#include "src/kernels/rocm/gemm/row_group.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"

namespace gufo::hip {

void LaunchFusedSwiGLUGEMV(const void* gate_w, core::GgmlType gate_type,
                           const void* up_w, core::GgmlType up_type,
                           const float* x, float* out,
                           std::size_t intermediate_size,
                           std::size_t hidden_size, hipStream_t stream) {
  const gemm::SwiGluRows map{{gate_w, gate_type, nullptr, intermediate_size},
                             {up_w, up_type, nullptr, intermediate_size},
                             x,
                             out};
  gemm::LaunchRowMap(map, 1, intermediate_size, hidden_size, stream);
}

bool TryLaunchPackedQuantSwiGLUFp32(core::GgmlType type, const void* w,
                                    const float* x, float* y,
                                    std::size_t tokens, std::size_t ff,
                                    std::size_t k, hipStream_t stream) {
  return ggml::TryPackedSwiGlu(type, w, x, y, tokens, ff, k, stream);
}
}  // namespace gufo::hip
#endif
