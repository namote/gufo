#include "src/models/embedding_gemma2/audio_processor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>

#include "src/kernels/rocm/audio/spectrum.hpp"

namespace gufo::models::embedding_gemma2 {

std::size_t AudioFeatures::soft_tokens() const noexcept {
  std::size_t count = 0;
  // Each stride-2 convolution slices the mask [::2].
  for (std::size_t i = 0; i < mask.size(); i += 4)
    count += mask[i] != 0;
  return count;
}

AudioFeatures ProcessAudio(std::span<const float> waveform,
                           std::size_t padding_samples,
                           const std::function<bool()>& is_cancelled) {
  if (waveform.empty() || waveform.size() > kMaxAudioSamples ||
      padding_samples > kMaxAudioSamples ||
      !std::ranges::all_of(waveform, [](float x) { return std::isfinite(x); }))
    throw std::invalid_argument(
        "embedding audio must contain 1 to 480000 finite 16-kHz samples");
  const std::size_t padded =
      (std::max(waveform.size(), padding_samples) + 127) / 128 * 128;
  // The official unfold consumes frame_length+1 samples, even with zero
  // preemphasis. Its last sample decides the frame mask but is not FFT input.
  const std::size_t frames =
      padded + kAudioFrame / 2 < kAudioFrame + 1
          ? 0
          : (padded + kAudioFrame / 2 - kAudioFrame - 1) / kAudioHop + 1;
  AudioFeatures result;
  result.values.resize(frames * kAudioMelBins, 0);
  result.mask.resize(frames, 0);
  static const audio::WindowedSpectrum<double> spectrum(kAudioFrame, kAudioFft);
  static const auto filters =
      audio::MelFilters<double>(kAudioFft / 2 + 1, kAudioMelBins,
                                kAudioSampleRate / 2.0, audio::MelScale::Htk);
  for (std::size_t frame = 0; frame < frames; ++frame) {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("embedding audio preprocessing cancelled");
    if (frame * kAudioHop + kAudioFrame / 2 >= waveform.size())
      continue;
    result.mask[frame] = 1;
    std::array<std::complex<double>, kAudioFft> fft{};
    std::array<double, kAudioMelBins> mel{};
    spectrum.Analyze(
        fft,
        [&](std::size_t j) {
          const auto sample =
              static_cast<std::ptrdiff_t>(frame * kAudioHop + j) -
              static_cast<std::ptrdiff_t>(kAudioFrame / 2);
          return sample >= 0 &&
                         static_cast<std::size_t>(sample) < waveform.size()
                     ? waveform[sample]
                     : 0.F;
        },
        [&](std::size_t f, std::complex<double> x) {
          const double magnitude = std::abs(x);
          for (std::size_t m = 0; m < kAudioMelBins; ++m)
            mel[m] += magnitude * filters[f * kAudioMelBins + m];
        });
    for (std::size_t m = 0; m < kAudioMelBins; ++m)
      result.values[frame * kAudioMelBins + m] =
          static_cast<float>(std::log(mel[m] + 0.001));
  }
  return result;
}
}  // namespace gufo::models::embedding_gemma2
