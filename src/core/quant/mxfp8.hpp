// E4M3 values with one UE8M0 exponent per 32 elements.
#pragma once

#include <cstdint>

namespace gufo::quant {

inline constexpr std::uint32_t kMx8MinExponent = 10, kMx8MaxExponent = 246;

/// BF16 bits of E4M3 code `q` (low byte; not 0x7F / 0xFF) times
/// 2^(`e` - 127), kMx8MinExponent <= e <= kMx8MaxExponent.
///   normal (biased exponent x >= 1): BF16 exponent x + e - 7, mantissa m << 4;
///   subnormal m x 2^-9 (x = 0, m = 1..7): normalised by p = floor(log2 m);
///   zero keeps its sign.
[[nodiscard]] constexpr std::uint32_t Mx8Bf16(std::uint32_t q,
                                              std::uint32_t e) {
  const std::uint32_t em = q & 0x7Fu, sign = (q & 0x80u) << 8;
  const std::uint32_t normal = (em << 4) + ((e - 7u) << 7);
  const std::uint32_t p = (em >= 4u ? 1u : 0u) + (em >= 2u ? 1u : 0u);
  const std::uint32_t sub = ((e - 10u + p) << 7) + (em << (7u - p));
  return sign | (em >= 8u ? normal : em == 0u ? 0u : sub);
}

/// Two BF16 of the codes in bytes 0, 1 (`half` 0) or 2, 3 (`half` 1) of `w`,
/// the earlier code in the low half: the packed layout of BF16 rows.
[[nodiscard]] constexpr std::uint32_t Mx8Bf16Pair(std::uint32_t w, int half,
                                                  std::uint32_t e) {
  const std::uint32_t b = w >> (16 * half);
  return Mx8Bf16(b & 0xFFu, e) | Mx8Bf16((b >> 8) & 0xFFu, e) << 16;
}

}  // namespace gufo::quant
