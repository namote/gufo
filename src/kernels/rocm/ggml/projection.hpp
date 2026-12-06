#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>

#include "src/core/gguf_reader.hpp"

namespace gufo::hip::ggml {

enum class Input { kF32, kPackedQ8, kTiledQ8 };

hipError_t PrepareProjection();

// A pair produces one output row-vector. Unsorted IDs are [token,slot].
// Sorted pairs are partitioned by offsets[e:e+1]. In both cases source and
// destination index their respective row-vectors; missing source gathers
// destination/input_divisor. ldx and ldy count scalar elements, including
// padding between packed Q8_1 input rows. Zero stride selects tight rows.
struct Rows {
  unsigned pairs, experts = 1, used = 1, ids_stride = 1, input_divisor = 1;
  std::size_t ldx = 0, ldy = 0;
  const int *ids{}, *source{}, *destination{}, *offsets{};
  const float* scale{};
  bool zero_invalid{};
  unsigned entries{};      // sorted indices, including padding; zero uses pairs
  unsigned source_rows{};  // physical input rows; zero uses ceil(pairs/divisor)
};

bool ProjectRows(core::GgmlType type, const void* w, const float* x, float* y,
                 std::size_t tokens, std::size_t m, std::size_t k,
                 std::size_t ldx, std::size_t ldy, hipStream_t stream);
bool ProjectRows(core::GgmlType type, const void* w, const hip_bfloat16* x,
                 float* y, std::size_t tokens, std::size_t m, std::size_t k,
                 std::size_t ldx, std::size_t ldy, hipStream_t stream);

// With both weights, two destinations receive independent products. A single
// destination instead receives SiLU(primary) * secondary.
bool ProjectIndexed(core::GgmlType type, const void* weights, const void* other,
                    const void* input, float* out, float* second, unsigned rows,
                    unsigned k, Rows map, Input format, hipStream_t stream);
}  // namespace gufo::hip::ggml
