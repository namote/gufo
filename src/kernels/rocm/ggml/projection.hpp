#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

#include "src/core/gguf_reader.hpp"
#include "src/kernels/rocm/moe/rows.hpp"

namespace gufo::hip::ggml {

enum class Input { kF32, kPackedQ8, kTiledQ8 };

hipError_t PrepareProjection();

using moe::Rows;

bool ProjectRows(core::GgmlType type, const void* w, const float* x, float* y,
                 std::size_t tokens, std::size_t m, std::size_t k,
                 std::size_t ldx, std::size_t ldy, hipStream_t stream);
bool ProjectRows(core::GgmlType type, const void* w, const hip_bfloat16* x,
                 float* y, std::size_t tokens, std::size_t m, std::size_t k,
                 std::size_t ldx, std::size_t ldy, hipStream_t stream);

constexpr bool FitsGridY(unsigned blocks) {
  return blocks && blocks <= std::numeric_limits<std::uint16_t>::max();
}

// Formats and widths handled by the expert-sorted packed Q8_1 routed down
// kernel in ProjectIndexed.
constexpr bool PackedExpertDownShape(core::GgmlType type, unsigned k,
                                     unsigned entries) {
  return (type == core::GgmlType::kQ5_1 || type == core::GgmlType::kQ8_0) &&
         k != 0 && k % 32 == 0 && entries && FitsGridY(1 + (entries - 1) / 8);
}

// With both weights, two destinations receive independent products. A single
// destination instead receives SiLU(primary) * secondary.
bool ProjectIndexed(core::GgmlType type, const void* weights, const void* other,
                    const void* input, float* out, float* second, unsigned rows,
                    unsigned k, Rows map, Input format, hipStream_t stream,
                    unsigned compute_units = 0);
}  // namespace gufo::hip::ggml
