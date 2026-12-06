#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "src/kernels/rocm/gemm/fp32_projection.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
namespace gufo::hip::gemm {
void StageBf16(const hip_bfloat16*, const float*, float*, std::size_t,
               std::size_t, std::size_t, hipStream_t);
void ProjectFp32(core::GgmlType type, const void* w, const float* x, float* y,
                 std::size_t tokens, std::size_t m, std::size_t k,
                 hipStream_t stream) {
  if (!tokens || !m || !k)
    return;
  if (!w || !x || !y || m > std::numeric_limits<unsigned>::max() - 7 ||
      k > std::numeric_limits<unsigned>::max() - 255)
    throw std::invalid_argument("invalid dense F32 projection");
  // The staged path uses vector-aligned BF16 weights and F32 inputs. Its
  // group grid maps output tiles to HIP's 16-bit y dimension.
  if (type == core::GgmlType::kBF16 && k % 8 == 0 && (m + 47) / 48 <= 65535 &&
      reinterpret_cast<std::uintptr_t>(w) % 16 == 0 &&
      reinterpret_cast<std::uintptr_t>(x) % 16 == 0) {
    while (tokens >= 16) {
      const auto groups = std::min<std::size_t>(
          tokens / 16, std::numeric_limits<unsigned>::max());
      StageBf16(static_cast<const hip_bfloat16*>(w), x, y, groups, m, k,
                stream);
      x += groups * 16 * k;
      y += groups * 16 * m;
      tokens -= groups * 16;
    }
  }
  while (tokens) {
    const auto count = std::min(tokens, std::size_t{65535} * 4);
    switch (type) {
      case core::GgmlType::kBF16:
        LaunchRows(static_cast<const hip_bfloat16*>(w), x, y, count, m, k, k, m,
                   stream);
        break;
      case core::GgmlType::kF16:
        LaunchRows(static_cast<const __half*>(w), x, y, count, m, k, k, m,
                   stream);
        break;
      case core::GgmlType::kF32:
        LaunchRows(static_cast<const float*>(w), x, y, count, m, k, k, m,
                   stream);
        break;
      default:
        throw std::invalid_argument("unsupported dense F32 projection type");
    }
    tokens -= count;
    x += count * k;
    y += count * m;
  }
}
}  // namespace gufo::hip::gemm
