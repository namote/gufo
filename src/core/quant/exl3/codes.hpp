#pragma once
#include <array>
#include <stdexcept>
#include <utility>

#include "src/core/quant/exl3/format.hpp"

namespace gufo::hip::exl3 {
/// Compile-time rate codes of the templated trellis kernels: K for an integer
/// rate K (1..8), kHalfRate + K for the half-integer rate K + 0.5 (mul1,
/// K = 1..3; the format's mask 0xAAAA: even positions take K bits, odd
/// positions K + 1, docs/EXL3-FORMAT.md "Positions").
inline constexpr int kHalfRate = 16;
constexpr int RateCode(int bits, bool half) noexcept {
  return half ? kHalfRate + bits : bits;
}

/// Compile-time trellis codes: a rate code plus kCodebookStride times the
/// codebook's index (mul1 0, mcg 1, 3inst 2). Every mul1 code equals its
/// rate code, so the mul1 kernels keep their instantiations (names and code)
/// and the codebook costs no runtime branch in any inner loop. The rate
/// helpers below take either form.
inline constexpr int kCodebookStride = 32;
inline constexpr int kCodebookMul1 = 0;
inline constexpr int kCodebookMcg = 1;
inline constexpr int kCodebook3Inst = 2;
constexpr int CodebookIndex(quant::exl3::Codebook codebook) noexcept {
  return codebook == quant::exl3::Codebook::kMul1  ? kCodebookMul1
         : codebook == quant::exl3::Codebook::kMcg ? kCodebookMcg
                                                   : kCodebook3Inst;
}
constexpr int TrellisCode(quant::exl3::Codebook codebook,
                          quant::exl3::BitRate rate) noexcept {
  return CodebookIndex(codebook) * kCodebookStride +
         RateCode(rate.bits, rate.half);
}
/// The rate code of a trellis code (its codebook dropped).
constexpr int CodeRate(int code) noexcept {
  return code % kCodebookStride;
}
/// The codebook index of a trellis code.
constexpr int CodeCodebook(int code) noexcept {
  return code / kCodebookStride;
}
constexpr quant::exl3::Codebook CodeCodebookEnum(int code) noexcept {
  return CodeCodebook(code) == kCodebookMul1  ? quant::exl3::Codebook::kMul1
         : CodeCodebook(code) == kCodebookMcg ? quant::exl3::Codebook::kMcg
                                              : quant::exl3::Codebook::k3Inst;
}
constexpr int RateBits(int code) noexcept {
  return code % kHalfRate;
}
constexpr bool RateHalf(int code) noexcept {
  return CodeRate(code) > kHalfRate;
}
/// Whether `code` is a format the trellis kernels take: integer K1..K8 for
/// every codebook, K1.5..K3.5 for mul1 (quant::exl3::Supports).
constexpr bool CodeSupported(int code) noexcept {
  const int cb = CodeCodebook(code);
  const int rate = CodeRate(code);
  if (cb < kCodebookMul1 || cb > kCodebook3Inst)
    return false;
  if (rate > kHalfRate)
    return cb == kCodebookMul1 && rate - kHalfRate >= 1 &&
           rate - kHalfRate <= 3;
  return rate >= 1 && rate <= 8;
}

/// Every supported trellis code: the mul1 rates first (integer, then half),
/// then mcg and 3inst.
inline constexpr int kTrellisCodes[] = {
    1,  2,  3,  4,  5,  6,  7,  8,  17, 18, 19,  // mul1
    33, 34, 35, 36, 37, 38, 39, 40,              // mcg
    65, 66, 67, 68, 69, 70, 71, 72};             // 3inst
inline constexpr std::size_t kTrellisCodeCount =
    sizeof(kTrellisCodes) / sizeof(kTrellisCodes[0]);

/// Whether the trellis kernels take `codebook` at `rate`.
constexpr bool TrellisSupported(quant::exl3::Codebook codebook,
                                quant::exl3::BitRate rate) noexcept {
  return quant::exl3::Supports(codebook, rate);
}

/// Pre-resolve a resident format once. Zero is reserved for hand-built
/// descriptors passed directly to operator tests and tools.
class BoundTrellisCode {
public:
  constexpr BoundTrellisCode() = default;
  constexpr BoundTrellisCode(quant::exl3::Codebook book,
                             quant::exl3::BitRate rate) {
    if (!TrellisSupported(book, rate))
      throw std::invalid_argument("unsupported EXL3 trellis format");
    code_ = static_cast<std::uint8_t>(TrellisCode(book, rate));
  }
  constexpr std::uint8_t Get(quant::exl3::Codebook book,
                             quant::exl3::BitRate rate) const {
    return code_ ? code_ : BoundTrellisCode(book, rate).code_;
  }

private:
  std::uint8_t code_{};
};

/// The operator table is constant-initialized. Only physically supported
/// book/rate combinations instantiate kernels.
template<class F>
constexpr auto TrellisLaunchTable(F select) {
  using Launch = decltype(select.template operator()<1>());
  std::array<Launch, kTrellisCodes[kTrellisCodeCount - 1] + 1> table{};
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    ((table[kTrellisCodes[I]] = select.template operator()<kTrellisCodes[I]>()),
     ...);
  }(std::make_index_sequence<kTrellisCodeCount>{});
  return table;
}
}  // namespace gufo::hip::exl3
