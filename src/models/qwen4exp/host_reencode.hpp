#ifndef GUFO_MODELS_QWEN4EXP_HOST_REENCODE_HPP_
#define GUFO_MODELS_QWEN4EXP_HOST_REENCODE_HPP_

// Host-side re-encoding of formats the HIP kernels do not decode into Q8_0
// (32 elements per block: an F16 scale, then 32 int8 codes), selected by
// route::UploadEncodingFor. Pure host code so the CPU test covers it. The
// same rules as upstream gufo's upload (Uploader::CopyAsQ8_0 in
// src/models/qwen4_35b_a3b/kernels/rocm/device_model.cpp@816c2f8a, rewritten
// here, not copied), except that Q6_K quantizes against the F16-rounded
// scale (below), which is slightly more accurate.
//
// IQ4_NL -> Q8_0 is exact: both formats use 32-element blocks with one F16
// scale d, IQ4_NL values are d * kValuesIq4Nl[nibble], and the code book is
// int8, so the Q8_0 block keeps d and stores the code book values. Dequantizing
// the Q8_0 block gives bit-identical floats.
//
// Q6_K and Q5_K -> Q8_0 round once more. For each 32-element block with
// amax = max |x| of the exactly dequantized Q6_K or Q5_K values (a Q5_K
// value d * sc * q - dmin * m is affine in its 5-bit code, which no int8
// code book holds exactly), d = F16(amax / 127) and
// q = round(x / d) (d is stepped up one F16 ulp at a time in the subnormal
// range until no code exceeds 127). Then |x - d * q| <= d / 2 for every
// element; for a normal d (amax >= 127 * 2^-14) that is <= amax / 254 *
// (1 + 2^-11), at most 0.40 % of the block's largest weight, and the error is
// zero for a block whose elements are all zero. (Q6_K itself carries about
// 6 bits per element and Q5_K about 5, so the added error is at most
// comparable with their own.) Q5_K is the format of the dense and HC
// tensors of the MTP block (blk.40) in Unsloth's Qwen4 UD-Q4_K_XL file,
// which upstream also re-encodes to Q8_0 at upload.

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"

namespace gufo::models::qwen4exp {

inline constexpr std::size_t kQ8_0BlockElements = 32;
inline constexpr std::size_t kQ8_0BlockBytes = 34;

/// Bytes of `rows` Q8_0 rows of `cols` elements (cols % 32 == 0).
[[nodiscard]] constexpr std::size_t Q8_0Bytes(std::size_t rows,
                                              std::size_t cols) noexcept {
  return rows * (cols / kQ8_0BlockElements) * kQ8_0BlockBytes;
}

/// Bytes of one row of `cols` elements stored as `type` on the device (F32,
/// F16, BF16 or a GGML block format), 0 for an unknown or misaligned format.
/// The head's row stride (draft tables) follows the uploaded type, which may
/// differ from the file's (BF16 converted to F16, IQ4_NL or Q6_K to Q8_0).
[[nodiscard]] std::size_t UploadedRowBytes(core::GgmlType type,
                                           std::size_t cols) noexcept;

/// Whether EncodeRowsQ8_0 reads `type` (IQ4_NL, Q6_K, Q5_K).
[[nodiscard]] constexpr bool CanEncodeQ8_0(core::GgmlType type) noexcept {
  return type == core::GgmlType::kIQ4_NL || type == core::GgmlType::kQ6_K ||
         type == core::GgmlType::kQ5_K;
}

/// Round-to-nearest-even float -> IEEE half bits (exposed for tests).
[[nodiscard]] std::uint16_t FloatToFp16Bits(float value) noexcept;

/// Encodes `rows` consecutive rows of `cols` elements (cols a multiple of 256
/// for Q6_K and Q5_K, 32 for IQ4_NL), each `src_row_bytes` apart, into
/// Q8_0Bytes(rows, cols) bytes at `dst`. Rows are independent.
void EncodeRowsQ8_0(core::GgmlType type, const std::uint8_t* src,
                    std::size_t src_row_bytes, std::size_t rows,
                    std::size_t cols, std::uint8_t* dst);

/// EncodeRowsQ8_0 split over at most `workers` threads (the calling thread
/// takes the first share); identical output.
void EncodeRowsQ8_0Parallel(core::GgmlType type, const std::uint8_t* src,
                            std::size_t src_row_bytes, std::size_t rows,
                            std::size_t cols, std::uint8_t* dst,
                            std::size_t workers);

/// Whether DecodeRowsF32 reads `type` (Q8_0, Q5_K, Q6_K, BF16, F16).
[[nodiscard]] constexpr bool CanDecodeF32(core::GgmlType type) noexcept {
  return type == core::GgmlType::kQ8_0 || type == core::GgmlType::kQ5_K ||
         type == core::GgmlType::kQ6_K || type == core::GgmlType::kBF16 ||
         type == core::GgmlType::kF16;
}

/// Decodes `rows` consecutive rows of `cols` elements, each `src_row_bytes`
/// apart, into rows * cols floats at `dst`: the exact values the format
/// stores (the GGML dequantization; BF16 and F16 widen exactly), with no
/// further rounding.
void DecodeRowsF32(core::GgmlType type, const std::uint8_t* src,
                   std::size_t src_row_bytes, std::size_t rows,
                   std::size_t cols, float* dst);

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_HOST_REENCODE_HPP_
