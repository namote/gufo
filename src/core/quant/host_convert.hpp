#ifndef GUFO_CORE_QUANT_HOST_CONVERT_HPP_
#define GUFO_CORE_QUANT_HOST_CONVERT_HPP_

// Host-side scalar conversions and the reference Q8_0 block encoder shared by
// the model loaders. Each function names its rounding rule; callers that need
// another rule keep their own and say why. IEEE arithmetic only: the division
// and rounding below must not be compiled under the fast-math flags some HIP
// targets use, or inline copies could differ between translation units.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__FAST_MATH__)
#error "host_convert.hpp needs IEEE arithmetic (fast math disabled)"
#endif

namespace gufo::quant {

/// BF16 bits as FP32 (exact).
[[nodiscard]] constexpr float Bf16ToFloat(std::uint16_t bits) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

/// FP32 to BF16 bits, round to nearest even. For finite input: a NaN may
/// become infinity or wrap to zero.
[[nodiscard]] constexpr std::uint16_t FloatToBf16Rne(float value) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >>
                                    16);
}

/// FloatToBf16Rne, except that a NaN stays a quiet NaN.
[[nodiscard]] constexpr std::uint16_t FloatToBf16RneQuietNan(
    float value) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
  return FloatToBf16Rne(value);
}

/// FP32 to IEEE binary16 bits, round to nearest even (as F16C's
/// _cvtss_sh(x, 0), which ggml's FP32_TO_FP16 uses). Overflow gives infinity
/// and a NaN gives the quiet NaN 0x7E00 with the input's sign.
[[nodiscard]] constexpr std::uint16_t FloatToHalfRne(float value) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t sign = (bits >> 16) & 0x8000U;
  const std::uint32_t magnitude = bits & 0x7FFFFFFFU;
  if (magnitude >= 0x47800000U)  // >= 65536, infinity or NaN
    return static_cast<std::uint16_t>(
        sign | (magnitude > 0x7F800000U ? 0x7E00U : 0x7C00U));
  if (magnitude < 0x38800000U) {  // below 2^-14: a subnormal half (or zero)
    if (magnitude < 0x33000000U)  // below 2^-25: rounds to zero
      return static_cast<std::uint16_t>(sign);
    const std::uint32_t mantissa = (magnitude & 0x7FFFFFU) | 0x800000U;
    const int shift = 126 - static_cast<int>(magnitude >> 23);  // 14..24
    const std::uint32_t kept = mantissa >> shift;
    const std::uint32_t rest = mantissa & ((1U << shift) - 1);
    const std::uint32_t halfway = 1U << (shift - 1);
    const std::uint32_t rounded =
        kept + (rest > halfway || (rest == halfway && (kept & 1U)) ? 1U : 0U);
    return static_cast<std::uint16_t>(sign | rounded);
  }
  // Normal: rebias 127 -> 15 and round the 13 dropped bits; a carry into the
  // exponent is right, up to infinity.
  return static_cast<std::uint16_t>(
      sign |
      (((magnitude - 0x38000000U) + 0xFFFU + ((magnitude >> 13) & 1U)) >> 13));
}

inline constexpr std::size_t kQ8_0RefBlockElements = 32;
inline constexpr std::size_t kQ8_0RefBlockBytes = 34;

/// One Q8_0 block (FP16 scale, 32 signed bytes) of 32 FP32 values with
/// ggml's quantize_row_q8_0_ref rule: d = amax / 127 rounded to FP16 once,
/// codes round(x / d) computed with the FP32 reciprocal of the unrounded d.
inline void EncodeQ8_0BlockRef(const float* values, std::uint8_t* out) {
  float amax = 0.0F;
  for (std::size_t j = 0; j < kQ8_0RefBlockElements; ++j)
    amax = std::max(amax, std::fabs(values[j]));
  const float d = amax / 127.0F;
  const float inverse = d != 0.0F ? 1.0F / d : 0.0F;
  const std::uint16_t scale = FloatToHalfRne(d);
  std::memcpy(out, &scale, sizeof(scale));
  for (std::size_t j = 0; j < kQ8_0RefBlockElements; ++j) {
    const auto code =
        static_cast<std::int8_t>(std::roundf(values[j] * inverse));
    std::memcpy(out + sizeof(scale) + j, &code, 1);
  }
}

}  // namespace gufo::quant

#endif  // GUFO_CORE_QUANT_HOST_CONVERT_HPP_
