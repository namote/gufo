#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "src/kernels/rocm/gemm/fp32_projection.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
namespace gufo::hip::gemm {
void StageBf16(const hip_bfloat16*, const float*, float*, std::size_t,
               std::size_t, std::size_t, hipStream_t);
// 48-row output tiles of the staged kernel (its wide instance); narrow
// outputs launch one-row-per-wave blocks, three per tile.
std::size_t StagedBf16Tiles(std::size_t m);
void ProjectFp32(core::GgmlType type, const void* w, const float* x, float* y,
                 std::size_t tokens, std::size_t m, std::size_t k,
                 hipStream_t stream) {
  if (!tokens || !m || !k)
    return;
  if (!w || !x || !y || m > std::numeric_limits<unsigned>::max() - 7 ||
      k > std::numeric_limits<unsigned>::max() - 255)
    throw std::invalid_argument("invalid dense F32 projection");
  // Token rows share one read of a BF16 weight vector in staged groups of
  // sixteen; each row equals the one-token RowDots result. Its group grid
  // maps output tiles to HIP's 16-bit y dimension. A partial group (two or
  // more rows) also runs staged once its output tiles fill sixteen blocks;
  // narrower outputs keep RowDots, whose four-row blocks spread wider.
  const auto tiles = StagedBf16Tiles(m);
  if (type == core::GgmlType::kBF16 && k % 8 == 0 && tiles <= kRowGridY &&
      reinterpret_cast<std::uintptr_t>(w) % 16 == 0 &&
      reinterpret_cast<std::uintptr_t>(x) % 16 == 0) {
    const bool ragged = tokens % 16 >= 2 && tiles >= 16;
    const auto staged = std::min<std::size_t>(
        ragged ? tokens : tokens / 16 * 16,
        std::size_t{std::numeric_limits<int>::max()} / 16 * 16);
    if (staged) {
      StageBf16(static_cast<const hip_bfloat16*>(w), x, y, staged, m, k,
                stream);
      x += staged * k;
      y += staged * m;
      tokens -= staged;
    }
  }
  while (tokens) {
    const auto count = std::min(tokens, std::size_t{kRowGridY} * 4);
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
