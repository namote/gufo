#include "src/kernels/rocm/moe/dispatch.hpp"
#pragma once

#include <limits>

#include "src/kernels/rocm/ggml/projection.hpp"
#include "src/kernels/rocm/moe/group.hpp"

namespace gufo::hip::ggml {

constexpr std::size_t PackedRowsBytes(std::size_t rows, std::size_t k) {
  return rows * ((k + 31) / 32) * 36;
}
constexpr bool PackRowsShape(unsigned rows) {
  // PackQ8Rows launches one grid.y block per input row.
  return FitsGridY(rows);
}
hipError_t PackRows(const float* input, void* output, unsigned rows, unsigned k,
                    hipStream_t stream);
hipError_t PackTiles(const float* input, void* output, unsigned rows,
                     unsigned k, hipStream_t stream);

using moe::ExpertRows;
using moe::GroupRows;

bool ProjectPacked(core::GgmlType type, const void* weights, const void* gate,
                   const void* x, float* out, unsigned m, unsigned tokens,
                   unsigned k, hipStream_t stream);
using PackedProjection = bool (*)(const void* weights, const void* gate,
                                  const void* x, float* out, unsigned m,
                                  unsigned tokens, unsigned k,
                                  hipStream_t stream);
enum class PackedOp { kProjection, kGated, kTiledHead, kDecodeOrder };
PackedProjection ResolvePackedProjection(PackedOp op, core::GgmlType type,
                                         unsigned k);
hipError_t PrepareRows();
}  // namespace gufo::hip::ggml
