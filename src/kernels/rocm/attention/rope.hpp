#pragma once

#include <cstdint>

namespace gufo::hip::attention {

struct DeviceRope {
  const std::int32_t* positions{
      nullptr};  ///< interleaved [physical token][T,H,W]
  std::uint32_t prefix_length{0};
  std::int32_t delta{0};
};

#if defined(__HIPCC__)
/// [11,11,10] interleaved multimodal RoPE.
/// Physical positions continue to index KV, SSM, PLE and causal masks.
__device__ inline float RopePosition(const DeviceRope* rope,
                                     std::uint32_t physical,
                                     std::uint32_t pair) {
  if (rope == nullptr)
    return static_cast<float>(physical);
  if (physical >= rope->prefix_length) {
    return static_cast<float>(static_cast<std::int64_t>(physical) +
                              rope->delta);
  }
  const auto axis = pair % 3 == 1 && pair < 33   ? 1
                    : pair % 3 == 2 && pair < 30 ? 2
                                                 : 0;
  return static_cast<float>(rope->positions[physical * 3 + axis]);
}
#endif

/// Launch constants shared by the CPU oracle and every HIP rope site.
struct YarnRope {
  std::uint32_t enabled{0};
  float low{0.0F};         ///< First ramped rotary pair.
  float high{0.0F};        ///< Pair from which frequencies are divided.
  float inv_factor{1.0F};  ///< 1 / factor.
  float mscale{1.0F};      ///< Multiplies cos and sin.
};

/// Frequency multiplier of rotary pair `pair`: 1 below `low`, 1 / factor
/// from `high`, linear between (HF `linear_ramp_factor`).
#if defined(__HIPCC__)
__host__ __device__
#endif
    inline float YarnPairMultiplier(const YarnRope& yarn,
                                    std::uint32_t pair) noexcept {
  const float width = yarn.high - yarn.low;
  const float span = width > 0.001F ? width : 0.001F;
  float ramp = (static_cast<float>(pair) - yarn.low) / span;
  ramp = ramp < 0.0F ? 0.0F : (ramp > 1.0F ? 1.0F : ramp);
  return 1.0F - ramp * (1.0F - yarn.inv_factor);
}

}  // namespace gufo::hip::attention
