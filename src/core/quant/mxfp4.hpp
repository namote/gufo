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
// read): each row of K inputs is
//   [K/2 code bytes][K/32 relative scale bytes][F32 row scale][4 zero bytes].
// Code byte j holds element 2j in its low nibble and element 2j + 1 in its
// high nibble; scale byte b covers elements [32b, 32b + 32). Why not 17-byte
// blocks (scale beside its codes): a lane's 16 values are 8 code bytes,
// which this layout keeps 8-byte aligned in every row when K % 256 == 0 (one
// dwordx2 load), and a row's scales are one contiguous run a wave reads in a
// single transaction; interleaved 17-byte blocks put every code run at an
// odd address. The 8-byte tail keeps the next row 8-byte aligned.
//
// Row-relative scales: checkpoint scales sit far below the F16 range (2^-63
// .. 2^-1 measured), so a row keeps its largest finite exponent e_max as the
// F32 row scale R = 2^(e_max - 127) and each block the relative exponent
// s - e_max (<= 0) as E8M0 byte s - e_max + 127. The F16 tiles decode
// value * 2^(s - e_max) in F16 and multiply R into the F32 sum, before any
// activation; the F32 GEMV does the same. A block more than kMxfp4FlushShift
// binary orders below e_max is flushed (codes and scale byte 0): its values
// are at most 6 * 2^-25 * R, the F16 subnormal floor relative to R, so
// every resident value is within kMxfp4FlushBound * R of the stored value
// (F16 rounding of the kept blocks' smallest values stays inside the same
// bound). Scale 255 (NaN) blocks stay NaN; a row with none finite has R = 1.
// Stacked experts follow each other, `rows` rows apiece.
namespace gufo::quant {

inline constexpr std::size_t kMxfp4Block = 32;

/// The row-scale tail of a resident row: F32 row scale and 4 zero bytes.
inline constexpr std::size_t kMxfp4RowTail = 8;
/// Blocks whose exponent is more than this below the row's are flushed.
inline constexpr int kMxfp4FlushShift = 24;
/// Bound on |resident - stored| per element, in units of the row scale.
inline constexpr float kMxfp4FlushBound = 6.F * 0x1p-25F;

/// Bytes of one resident MXFP4 row of `k` inputs; 0 unless k % 32 == 0.
[[nodiscard]] constexpr std::size_t Mxfp4RowBytes(std::size_t k) noexcept {
  return k && k % kMxfp4Block == 0 ? k / 2 + k / kMxfp4Block + kMxfp4RowTail
                                   : 0;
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
/// tight) out as resident rows at `dst` (rows * Mxfp4RowBytes(k) bytes):
/// nibble order resolved, scales made row-relative, far blocks flushed.
/// Returns false for k % 32 != 0.
inline bool LayMxfp4Rows(const std::uint8_t* codes, const std::uint8_t* scales,
                         std::size_t rows, std::size_t k, Mxfp4Nibbles order,
                         std::uint8_t* dst) noexcept {
  const auto row_bytes = Mxfp4RowBytes(k);
  if (!row_bytes)
    return false;
  const std::size_t blocks = k / kMxfp4Block;
  for (std::size_t r = 0; r < rows; ++r) {
    auto* out = dst + r * row_bytes;
    const auto* in = codes + r * (k / 2);
    const auto* scale = scales + r * blocks;
    int top = -1;
    for (std::size_t b = 0; b < blocks; ++b)
      if (scale[b] != 0xFF && int(scale[b]) > top)
        top = scale[b];
    if (top < 0)
      top = 127;
    for (std::size_t b = 0; b < blocks; ++b) {
      const bool flush = scale[b] != 0xFF && scale[b] + kMxfp4FlushShift < top;
      for (std::size_t j = b * kMxfp4Block / 2; j < (b + 1) * kMxfp4Block / 2;
           ++j)
        out[j] = flush ? 0
                 : order == Mxfp4Nibbles::kLowEven
                     ? in[j]
                     : std::uint8_t(in[j] >> 4 | in[j] << 4);
      out[k / 2 + b] = scale[b] == 0xFF ? 0xFF
                       : flush          ? 0
                                        : std::uint8_t(scale[b] - top + 127);
    }
    const float row_scale = E8m0Value(std::uint8_t(top));
    std::memcpy(out + k / 2 + blocks, &row_scale, sizeof(row_scale));
    std::memset(out + k / 2 + blocks + sizeof(row_scale), 0,
                kMxfp4RowTail - sizeof(row_scale));
  }
  return true;
}

/// The F32 row scale R of one resident row of `k` inputs.
[[nodiscard]] inline float Mxfp4RowScale(const std::uint8_t* row,
                                         std::size_t k) noexcept {
  float scale;
  std::memcpy(&scale, row + k / 2 + k / kMxfp4Block, sizeof(scale));
  return scale;
}

/// Element `i` of one resident row of `k` inputs (exact in F32; the F16
/// tiles may round it by less than kMxfp4FlushBound * R).
[[nodiscard]] inline float Mxfp4ResidentValue(const std::uint8_t* row,
                                              std::size_t k,
                                              std::size_t i) noexcept {
  return Mxfp4StoredValue(row, row + k / 2, i, Mxfp4Nibbles::kLowEven) *
         Mxfp4RowScale(row, k);
}

}  // namespace gufo::quant
