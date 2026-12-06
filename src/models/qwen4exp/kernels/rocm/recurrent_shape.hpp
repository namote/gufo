#pragma once

#include <cstdint>

namespace gufo::models::qwen4exp::rocm {
// A decode convolution tile is one thread's token vector. Verification
// includes the anchor, followed by the proposals to retain or roll back.
inline constexpr std::uint32_t kRecurrentTileRows = 8;
inline constexpr std::uint32_t kProposalRows = kRecurrentTileRows - 1;

inline constexpr std::uint32_t kSsmConvTaps = 4;

// Both fused prefill kernels write unrotated rows. The decode epilogue
// can additionally rotate its output for an EXL3 projection.
enum class GdnPrefillRoute { kDecode, kConvolve, kPrefill };
inline GdnPrefillRoute SelectGdnPrefill(
    bool row_split, bool state_snapshots, bool stable_conv, bool convolved,
    std::uint32_t taps, bool conv_snapshots, bool f32_only, const float* qkv,
    std::uint32_t qkv_stride, const float* z, std::uint32_t z_stride,
    const float* conv_scratch, std::uint32_t channels) {
  if (!row_split || state_snapshots)
    return GdnPrefillRoute::kDecode;
  const auto aligned = [](const float* p, std::uint32_t stride,
                          std::uint32_t floats) {
    return stride % floats == 0 &&
           reinterpret_cast<std::uintptr_t>(p) % (floats * sizeof(float)) == 0;
  };
  if (stable_conv && !convolved && taps == kSsmConvTaps && !conv_snapshots &&
      f32_only && aligned(qkv, qkv_stride, 2) && aligned(z, z_stride, 2))
    return GdnPrefillRoute::kConvolve;
  if (aligned(conv_scratch, channels, 4) && aligned(z, z_stride, 4))
    return GdnPrefillRoute::kPrefill;
  return GdnPrefillRoute::kDecode;
}
}  // namespace gufo::models::qwen4exp::rocm
