#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/kernels/rocm/gemm/fp32_projection.hpp"
#include "src/models/qwen/gemm_route.hpp"
#include "src/models/qwen/hip/ops/gemv.hpp"

namespace gufo::hip {

void LaunchGEMV(const void* A, core::GgmlType a_type, const float* x, float* y,
                std::size_t M, std::size_t K, hipStream_t stream,
                models::qwen::QwenGemmMode mode) {
  const auto resolution = models::qwen::ResolveQwenGemmRoute(
      {.type = a_type, .batch_size = 1, .m = M, .k = K, .mode = mode});
  switch (resolution.route) {
    case models::qwen::QwenGemmRoute::kHipQuantDirect:
      LaunchQ8KBlockGEMV(A, a_type, x, y, M, K, stream);
      return;
    case models::qwen::QwenGemmRoute::kHipDenseRow:
      detail::EmitGemvDispatch(
          M, K, a_type == core::GgmlType::kBF16,
          models::qwen::QwenGemmRouteName(resolution.route));
      gemm::ProjectFp32(a_type, A, x, y, 1, M, K, stream);
      return;
    default:
      std::abort();
  }
}

}  // namespace gufo::hip
#endif
