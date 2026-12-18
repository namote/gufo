#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

// MXFP4 (OCP microscaling FP4): blocks of 32 e2m1 values sharing one E8M0
// scale. Value = e2m1(code) * 2^(scale - 127).
//
// Resident layout (GgmlType::kMXFP4 rows, the layout the routed kernels
// read): each row of K inputs is [K/2 code bytes][K/32 scale bytes]. Code
// byte j holds element 2j in its low nibble and element 2j + 1 in its high
// nibble; scale byte b covers elements [32b, 32b + 32). Row bytes 17K/32,
// as many as the stored tensors. Why not 17-byte blocks (scale beside its
// codes): a lane's 16 values are 8 code bytes, which this layout keeps
// 8-byte aligned in every row when K % 256 == 0 (one dwordx2 load), and a
// row's scales are one contiguous run a wave reads in a single transaction;
// interleaved 17-byte blocks put every code run at an odd address.
// Stacked experts follow each other, `rows` rows apiece.
namespace gufo::quant {

inline constexpr std::size_t kMxfp4Block = 32;

/// Bytes of one resident MXFP4 row of `k` inputs; 0 unless k % 32 == 0.
[[nodiscard]] constexpr std::size_t Mxfp4RowBytes(std::size_t k) noexcept {
  return k && k % kMxfp4Block == 0 ? k / 2 + k / kMxfp4Block : 0;
}

/// e2m1 magnitudes of codes 0-7; bit 3 is the sign.
inline constexpr float kE2m1Magnitude[8]{0.F, 0.5F, 1.F, 1.5F,
                                         2.F, 3.F,  4.F, 6.F};

[[nodiscard]] constexpr float E2m1Value(unsigned code) noexcept {
  const float m = kE2m1Magnitude[code & 7];
  return code & 8 ? -m : m;
}

/// 2^(s - 127); 255 is NaN (OCP E8M0).
[[nodiscard]] inline float E8m0Value(std::uint8_t s) noexcept {
  if (s == 0xFF)
    return std::numeric_limits<float>::quiet_NaN();
  return std::ldexp(1.F, int(s) - 127);
}

/// Which nibble of a stored code byte holds the even element. Fixed per
/// checkpoint at load.
enum class Mxfp4Nibbles : std::uint8_t { kLowEven, kHighEven };

/// Element `i` of a stored row (`codes` K/2 bytes, `scales` K/32 bytes).
[[nodiscard]] inline float Mxfp4StoredValue(const std::uint8_t* codes,
                                            const std::uint8_t* scales,
                                            std::size_t i,
                                            Mxfp4Nibbles order) noexcept {
  const unsigned byte = codes[i / 2];
  const bool high = (i % 2 == 1) == (order == Mxfp4Nibbles::kLowEven);
  return E2m1Value(high ? byte >> 4 : byte & 15) *
         E8m0Value(scales[i / kMxfp4Block]);
}

/// Lays `rows` stored rows (codes `rows` x K/2, scales `rows` x K/32, both
/// tight) out as resident rows at `dst` (rows * Mxfp4RowBytes(k) bytes).
/// Returns false for k % 32 != 0.
inline bool LayMxfp4Rows(const std::uint8_t* codes, const std::uint8_t* scales,
                         std::size_t rows, std::size_t k, Mxfp4Nibbles order,
                         std::uint8_t* dst) noexcept {
  const auto row_bytes = Mxfp4RowBytes(k);
  if (!row_bytes)
    return false;
  for (std::size_t r = 0; r < rows; ++r) {
    auto* out = dst + r * row_bytes;
    const auto* in = codes + r * (k / 2);
    for (std::size_t j = 0; j < k / 2; ++j)
      out[j] = order == Mxfp4Nibbles::kLowEven
                   ? in[j]
                   : std::uint8_t(in[j] >> 4 | in[j] << 4);
    std::memcpy(out + k / 2, scales + r * (k / kMxfp4Block), k / kMxfp4Block);
  }
  return true;
}

/// Whether every value of rows with these E8M0 scales is an F16 value
/// (6 * 2^(s - 127) <= 65504) not flushed below 2^-24 by an F16 scale: the
/// range of the F16 WMMA expert tiles, which decode value * scale in F16.
/// Outside it a binder keeps the F32 tile GEMV for the bank.
[[nodiscard]] inline bool Mxfp4HalfRange(const std::uint8_t* scales,
                                         std::size_t count) noexcept {
  for (std::size_t i = 0; i < count; ++i)
    if (scales[i] < 127 - 24 || scales[i] > 127 + 13)
      return false;
  return true;
}

/// Element `i` of one resident row of `k` inputs.
[[nodiscard]] inline float Mxfp4ResidentValue(const std::uint8_t* row,
                                              std::size_t k,
                                              std::size_t i) noexcept {
  return Mxfp4StoredValue(row, row + k / 2, i, Mxfp4Nibbles::kLowEven);
}

}  // namespace gufo::quant
