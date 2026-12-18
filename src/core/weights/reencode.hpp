#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/core/quant/ggml_dequant.hpp"

namespace gufo::core::weights {

using ReferenceRowEncoder = void (*)(std::span<const float>, std::uint8_t*);
ReferenceRowEncoder ResolveReferenceRowEncoder(GgmlType type,
                                               std::size_t width) noexcept;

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
  return type == core::GgmlType::kBF16 || type == core::GgmlType::kIQ4_NL ||
         type == core::GgmlType::kQ6_K || type == core::GgmlType::kQ5_K;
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

/// Microscaled E4M3 weights stored wide ("MXFP8": BF16 values `src`, rows
/// `src_row_bytes` apart, with an F32 power-of-two scale per `block` inputs
/// of a row, `scales` [rows][cols / block]), as Q8_0. Each value is first
/// given its definition's rounding, w_q = e4m3(clamp(w / s, +-448)) * s
/// (round to nearest even, subnormals included), then each 32-value block
/// is Q8_0-encoded (quant::EncodeQ8_0BlockRef). Throws std::invalid_argument
/// unless cols % 32 == 0, block > 0 and cols % block == 0.
void EncodeScaledE4m3RowsQ8_0(const std::uint8_t* src,
                              std::size_t src_row_bytes, const float* scales,
                              std::size_t block, std::size_t rows,
                              std::size_t cols, std::uint8_t* dst,
                              std::size_t workers);

/// Expand rows to F16, BF16 or F32. Trailing bytes in padded rows are zero.
void DecodeFloatRows(GgmlType stored, GgmlType resident,
                     const std::uint8_t* source, std::size_t source_stride,
                     std::size_t rows, std::size_t columns,
                     std::uint8_t* destination, std::size_t destination_stride,
                     std::size_t workers);

/// Whether DecodeRowsF32 reads `type` (Q8_0, Q5_K, Q6_K, BF16, F16).
[[nodiscard]] constexpr bool CanDecodeF32(core::GgmlType type) noexcept {
  return type == core::GgmlType::kQ8_0 || type == core::GgmlType::kQ5_K ||
         type == core::GgmlType::kQ6_K || type == core::GgmlType::kBF16 ||
         type == core::GgmlType::kF16;
}

using quant::DecodeRowsF32;

}  // namespace gufo::core::weights
