#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace gufo::test {
// The DFT of one unit impulse has constant magnitude in every frequency bin.
// Integrate the triangular band directly at the sampled frequencies.
inline float SlaneyImpulseGain(unsigned band, unsigned bands, unsigned rate,
                               unsigned fft) {
  const float max_mel = 15.F + 27.F * std::log(rate / 2000.F) / std::log(6.4F);
  const auto edge = [&](unsigned index) {
    const float mel = max_mel * index / (bands + 1);
    return mel <= 15.F ? mel * (200.F / 3.F)
                       : 1000.F * std::pow(6.4F, (mel - 15.F) / 27.F);
  };
  const float left = edge(band), middle = edge(band + 1),
              right = edge(band + 2);
  float area = 0;
  for (unsigned k = 0; k <= fft / 2; ++k) {
    const float hz = float(k * rate) / fft;
    if (hz > left && hz < right)
      area += hz < middle ? (hz - left) / (middle - left)
                          : (right - hz) / (right - middle);
  }
  return 2.F * area / (right - left);
}
}  // namespace gufo::test
