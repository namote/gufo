#pragma once

#include <limits>

#include "src/kernels/rocm/ggml/projection.hpp"

namespace gufo::hip::ggml {

constexpr std::size_t PackedRowsBytes(std::size_t rows, std::size_t k) {
  return rows * ((k + 31) / 32) * 36;
}
hipError_t PackRows(const float* input, void* output, unsigned rows, unsigned k,
                    hipStream_t stream);
hipError_t PackTiles(const float* input, void* output, unsigned rows,
                     unsigned k, hipStream_t stream);

// Stable expert buckets. Empty slots and out-of-range identifiers are omitted.
// Each bucket is padded to alignment with -1 in both row arrays.
hipError_t GroupRows(const int* ids, int* source, int* destination,
                     int* offsets, unsigned tokens, unsigned experts,
                     unsigned used, unsigned ids_stride, unsigned source_stride,
                     unsigned alignment, hipStream_t stream);

// Reuse a router's counts when only the expert partition matters. Assignment
// order within each bucket is unspecified. Cursors are caller-owned scratch.
hipError_t GroupCountedRows(const int* ids, const unsigned* counts,
                            int* cursors, int* source, int* destination,
                            int* offsets, unsigned tokens, unsigned experts,
                            unsigned used, unsigned alignment,
                            hipStream_t stream);

inline Rows ExpertRows(unsigned tokens, unsigned experts, unsigned used,
                       const int* ids, bool zero_invalid = true) {
  const auto pairs = std::size_t(tokens) * used;
  return {.pairs = pairs <= std::numeric_limits<unsigned>::max()
                       ? unsigned(pairs)
                       : 0,
          .experts = experts,
          .used = used,
          .ids_stride = used,
          .input_divisor = used,
          .ids = ids,
          .zero_invalid = zero_invalid};
}

bool ProjectPacked(core::GgmlType type, const void* weights, const void* gate,
                   const void* x, float* out, unsigned m, unsigned tokens,
                   unsigned k, hipStream_t stream);
hipError_t PrepareRows();
}  // namespace gufo::hip::ggml
