#include "src/models/qwen3_tts/audio.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

#include "src/kernels/rocm/audio/spectrum.hpp"

namespace gufo::models::qwen3_tts {
namespace {
constexpr std::size_t kSampleRate = 24000;
constexpr std::size_t kFft = 1024;
constexpr std::size_t kFrequencyBins = kFft / 2 + 1;
constexpr std::size_t kHop = 256;
constexpr std::size_t kPrepad = (kFft - kHop) / 2;
}  // namespace
SpeakerFeatures ComputeSpeakerFeatures(const AudioBuffer& audio) {
  std::vector<float> waveform = ResampleMono(audio, kSampleRate);
  if (waveform.empty()) {
    throw std::invalid_argument(
        "Qwen3-TTS speaker encoder requires reference audio");
  }
  const auto padded = audio::ReflectPad(waveform, kPrepad);
  if (padded.size() < kFft) {
    throw std::invalid_argument(
        "Qwen3-TTS reference audio is too short for speaker encoding");
  }
  const std::size_t frames = 1 + (padded.size() - kFft) / kHop;
  std::vector<float> magnitude(kFrequencyBins * frames, 0.0F);
  static const audio::WindowedSpectrum<float> spectrum(kFft, kFft);
  std::vector<std::complex<float>> work(kFft);
  for (std::size_t frame = 0; frame < frames; ++frame)
    spectrum.Analyze(
        work, [&](std::size_t i) { return padded[frame * kHop + i]; },
        [&](std::size_t bin, std::complex<float> x) {
          magnitude[bin * frames + frame] = std::sqrt(std::norm(x) + 1.e-9F);
        });
  static const auto filter =
      audio::MelFilters<float>(kFrequencyBins, kSpeakerMelBins,
                               kSampleRate * 0.5F, audio::MelScale::Slaney);
  SpeakerFeatures result;
  result.frames = frames;
  result.values.resize(frames * kSpeakerMelBins);
  for (std::size_t frame = 0; frame < frames; ++frame) {
    for (std::size_t mel = 0; mel < kSpeakerMelBins; ++mel) {
      long double sum = 0.0;
      for (std::size_t bin = 0; bin < kFrequencyBins; ++bin) {
        sum += static_cast<long double>(filter[bin * kSpeakerMelBins + mel]) *
               magnitude[bin * frames + frame];
      }
      result.values[frame * kSpeakerMelBins + mel] =
          std::log(std::max(static_cast<float>(sum), 1.0e-5F));
    }
  }
  return result;
}

}  // namespace gufo::models::qwen3_tts
