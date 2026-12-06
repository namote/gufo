#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/elementwise/rotation.hpp"
#include "src/models/qwen/hip/ops/hadamard.hpp"

namespace gufo::hip {
void LaunchRotateRowsFp32(float* x, const std::uint32_t* signs,
                          std::size_t rows, std::size_t k, hipStream_t stream) {
  elementwise::RotateSegments(
      k, rows, signs, [x] __device__(std::size_t i) { return x[i]; },
      [x] __device__(std::size_t i, float v) { x[i] = v; }, stream);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
