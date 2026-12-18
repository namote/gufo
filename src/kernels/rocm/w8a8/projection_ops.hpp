#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::hip::w8a8 {
/// Scaled SiLU of a packed Q8 projection. Output groups contain 32 channels.
bool HcDownSiluQ8_1(const void* weights, const void* input, float* lo,
                    float scale, std::uint32_t rows, std::uint32_t k_padded,
                    void* lo_q8, hipStream_t stream, std::uint32_t cols,
                    std::uint32_t channels);
/// Resolves the packed and tiled kernels without launching.
hipError_t PrepareHcDecodeKernels();

/// W8A8 route for wide batches over Q8_0 weights: activations quantized per
/// 32-wide block into the tiled fragment layout (`Q8TiledBytes(batch, k)`
/// bytes, padded to the GEMM's 128-token macro tile), then an int8 WMMA
/// GEMM. out is [batch][m]. W8A8Gemm returns false, launching nothing, when
/// k is not a multiple of 32; QuantizeQ8Tiled throws std::invalid_argument.
std::size_t Q8TiledBytes(std::size_t batch, std::size_t k);
void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream);

/// F16 values (count % 32 == 0) to ggml Q8_0 blocks: d = amax / 127 as
/// F16, codes round(x * (1 / d)), each step IEEE-rounded like the host's.
void QuantizeHalfQ8_0(const void* half, void* q8, std::size_t count,
                      hipStream_t stream);
bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream);
/// Q8_0 x F16 route (Q8HalfTiles): F32 rows narrowed to F16, then the tile
/// GEMM over F16 rows of stride ldx >= k (ldx % 8 == 0 when ldx != k). out is
/// [batch][m]; Q8HalfGemm returns false, launching nothing, on an empty
/// shape or k % 32 != 0.
void NarrowHalf(const float* x, __half* out, std::size_t count,
                hipStream_t stream);
bool Q8HalfGemm(const void* w, const __half* x, float* out, std::size_t batch,
                std::size_t m, std::size_t k, std::size_t ldx,
                hipStream_t stream);
/// Packed down projection, scaled SiLU and half output.
bool HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                   std::uint32_t n_tokens, hipStream_t stream,
                   std::uint32_t rows, std::uint32_t cols);

}  // namespace gufo::hip::w8a8
