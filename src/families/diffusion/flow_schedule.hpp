#pragma once

#include <array>
#include <cstddef>
#include <span>

namespace gufo::families::diffusion {

enum class FlowShiftArithmetic { RoundedProducts, Reciprocal };

struct SigmaTrack {
  std::span<float> sigmas;
  float shift;
};

// The two forms of the same rational shift preserve the rounding of the
// scalar reciprocal and eager float32 tensor schedules respectively.
template<FlowShiftArithmetic arithmetic>
float ShiftedSigma(float t, float shift) {
  if constexpr (arithmetic == FlowShiftArithmetic::Reciprocal) {
    return shift / (shift + (1.0F / t - 1.0F));
  } else {
    const volatile float numerator = shift * t;
    const volatile float offset = (shift - 1.0F) * t;
    const volatile float denominator = 1.0F + offset;
    const volatile float result = numerator / denominator;
    return result;
  }
}

// The tracks have the same nonzero length. They share the time grid and end
// at zero. The caller may stretch the positive part of each schedule.
template<FlowShiftArithmetic arithmetic, std::size_t tracks>
void FillShiftedSigmas(const std::array<SigmaTrack, tracks>& schedule,
                       auto time_at) {
  const auto evaluations = schedule.front().sigmas.size() - 1;
  for (std::size_t i = 0; i < evaluations; ++i) {
    const float t = time_at(i);
    for (const auto& [sigmas, shift] : schedule)
      sigmas[i] = ShiftedSigma<arithmetic>(t, shift);
  }
  for (const auto& track : schedule)
    track.sigmas.back() = 0.0F;
}

}  // namespace gufo::families::diffusion
