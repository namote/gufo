#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>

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

// With both weights, two destinations receive independent products. A single
// destination instead receives SiLU(primary) * secondary.
bool ProjectIndexed(core::GgmlType type, const void* weights, const void* other,
                    const void* input, float* out, float* second, unsigned rows,
                    unsigned k, Rows map, Input format, hipStream_t stream,
                    unsigned compute_units = 0);
}  // namespace gufo::hip::ggml
