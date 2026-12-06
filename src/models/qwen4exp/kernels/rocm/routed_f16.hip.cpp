// Routed expert GEMMs on the F16 WMMA cores over GGUF weights, with
// their assignment compaction, padding bounds and scatter.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include <stdexcept>

#include "src/kernels/rocm/ggml/indexed_half.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {

// Routed expert GEMMs: assignment rows are compacted by expert with every
// bucket padded to a 16-row tile (`pad_bounds`), so a token tile never
// straddles experts; `rows_out` maps a compact row to its (token, slot)
// output row or -1 for padding.
constexpr std::size_t kRoutedTileTokens = 16;

}  // namespace

std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts) {
  return slots + (n_experts * (kRoutedTileTokens - 1));
}

void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream) {
  const auto status = ::gufo::hip::ggml::GroupCountedRows(
      ids, counts, cursors, rows_token, rows_slot, pad_bounds, n_tokens,
      n_experts, k, kRoutedTileTokens, stream);
  if (status != hipSuccess)
    throw std::invalid_argument(hipGetErrorString(status));
}

bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* gate, float* out, __half* half, std::size_t m,
                   std::size_t k, hipStream_t stream) {
  return ::gufo::hip::ggml::ProjectHalfTiles(
      static_cast<core::GgmlType>(type), w, nullptr, x,
      {tiles, pad_bounds, rows_in, rows_out, n_tiles, tile_rows}, gate, out,
      half, m, k, stream);
}

bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream) {
  return ::gufo::hip::ggml::ProjectHalfTiles(
      static_cast<core::GgmlType>(type), gate, up, x,
      {tiles, pad_bounds, rows_in, rows_out, n_tiles, 128}, nullptr, nullptr,
      out, m, k, stream);
}
}  // namespace gufo::models::qwen4exp::rocm
