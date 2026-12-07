#pragma once

#include "src/core/quant/exl3/device.hpp"
#include "src/kernels/rocm/ggml/sketch.hpp"

namespace gufo::hip::ggml {

/// Rows of the EXL3 head the 4-bit draft copy converts per pass.
inline constexpr std::uint32_t kDraftHeadQ4KChunkRows = 2048;
/// Floats each of BuildDraftHeadQ4K's two scratch buffers needs.
std::size_t DraftHeadQ4KChunkFloats(std::uint32_t cols);
/// GGML Q4_K bytes (rows x head.k / 256 blocks of 144 bytes) of the first
/// `rows` output rows of an EXL3 projection, quantized from its exact dense
/// values with ggml's reference quantize_row_q4_K_ref arithmetic. For the
/// MTP draft head prefix (DeviceModel::SetDraftVocab); head.k % 256 == 0 and
/// rows % 128 == 0. Throws std::runtime_error on a launch failure.
void BuildDraftHeadQ4K(const quant::exl3::DeviceLinear& head,
                       std::uint32_t rows, void* q4k, float* scratch_a,
                       float* scratch_b, hipStream_t stream);
/// GGML Q4_K bytes of `rows` Q8_0 rows (cols % 256 == 0): each superblock's
/// dequantized values through the same quantize_row_q4_K_ref arithmetic
/// (encode_q4k.hpp). The Q4_K draft head prefix of a Q8_0 head (upstream
/// #1459). Throws std::runtime_error on a launch failure.
void QuantizeQ8_0ToQ4K(const void* q8, void* q4k, std::size_t rows,
                       std::uint32_t cols, hipStream_t stream);
/// A two-bit sketch of Q4_K rows (cols % 256 == 0, at most 256 groups of
/// 32): per group one SketchGroup and one byte e, the group's scale
/// being row_scales[row] * 2^(-e / 16). Throws std::runtime_error on a
/// launch failure.
void SketchQ4K(const void* q4k, SketchGroup* codes, std::uint8_t* scales,
               float* row_scales, std::size_t rows, std::uint32_t cols,
               hipStream_t stream);

hipError_t PrepareDraftEncoding();

}  // namespace gufo::hip::ggml
