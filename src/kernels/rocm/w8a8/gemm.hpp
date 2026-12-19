#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/w8a8/shape.hpp"

namespace gufo::hip::w8a8 {
bool Gemm(const void* w, const void* x, float* out, std::size_t tokens,
          std::size_t m, std::size_t k, hipStream_t stream);
bool SiluHalfGemm(const void* w, const void* x, __half* out, std::size_t tokens,
                  std::size_t m, std::size_t k, hipStream_t stream,
                  float scale);
void GemmWave64(Tile tile, const void* w, const void* x, float* y,
                std::size_t tokens, std::size_t m, std::size_t k,
                hipStream_t stream);
void SwiGluTiledGemm(const void* up, const void* x, const float* gate,
                     void* output, std::size_t tokens, std::size_t m,
                     std::size_t k, hipStream_t stream);
// A verification can combine rows from several sessions. Preserve the
// single-row reduction across all tiles when the caller needs decode order.
enum class PackedOrder { kAutomatic, kDecode };
bool PackedGemm(const void* weights, const void* gate, const void* input,
                float* output, unsigned tokens, unsigned rows, unsigned k,
                std::size_t input_blocks, hipStream_t stream, PackedOrder order,
                void* packed_output = nullptr, unsigned padded = 0,
                float scale = 1.0F);
hipError_t PreparePacked();
using Anchor = void (*)();
Anchor Wave64Anchor();
}  // namespace gufo::hip::w8a8
