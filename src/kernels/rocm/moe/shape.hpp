#pragma once

#include <cstdint>

namespace gufo::hip::moe {
/// The softmax router's widest instance and its shared choice array.
constexpr bool RouterTopKShape(std::uint32_t experts, std::uint32_t used) {
  return experts && experts <= 1024 && used && used <= 32 && used <= experts;
}

/// Gate/up reduces over hidden; down reduces over the expert activation.
struct ExpertAlignment {
  int hidden, ff;

  constexpr bool Supports(std::int64_t hidden_width,
                          std::int64_t ff_width) const {
    return hidden_width > 0 && ff_width > 0 && hidden_width % hidden == 0 &&
           ff_width % ff == 0;
  }
};
/// Packed banks must hold whole quantization blocks in each reduction row.
inline constexpr ExpertAlignment kQ8Experts{32, 32};
inline constexpr ExpertAlignment kNvfp4Experts{64, 64};
inline constexpr ExpertAlignment kMxExperts{32, 32};
/// BF16 prefill splits four F32 input channels at once and interleaves
/// gate/up in pairs of 16-channel WMMA output fragments.
inline constexpr ExpertAlignment kBf16Experts{4, 16};
}  // namespace gufo::hip::moe
