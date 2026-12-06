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
bool PackedGemm(const void* weights, const void* gate, const void* input,
                float* output, unsigned tokens, unsigned rows, unsigned k,
                std::size_t input_blocks, hipStream_t stream,
                void* packed_output = nullptr, unsigned padded = 0,
                float scale = 1.0F);
// Routed weights are [experts][rows][k/32]. Explicit Q8_1 inputs use
// their caller's padded block stride. Negative slots write zero.
bool RoutedPackedGemm(const void* weights, const void* other, const void* x,
                      const int32_t* ids, float* out, float* other_out,
                      int tokens, int experts, int used, int rows, int k,
                      size_t stride, hipStream_t stream);
// Permutation maps contain token and destination slot per entry of the
// expert's [bounds[e],bounds[e+1]) row range.
void RoutedTiledGemm(const void* w, const void* tiled, float* out,
                     const int32_t* source, const int32_t* dest,
                     const int32_t* bounds, int tokens, int experts, int used,
                     int rows, int k, hipStream_t stream);
hipError_t PreparePacked();
using Anchor = void (*)();
Anchor Wave64Anchor();
}  // namespace gufo::hip::w8a8
