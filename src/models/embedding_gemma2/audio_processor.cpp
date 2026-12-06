#include "src/models/embedding_gemma2/audio_processor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <sstream>
#include <stdexcept>

#include "src/core/json.hpp"
#include "src/kernels/rocm/audio/spectrum.hpp"

namespace gufo::models::embedding_gemma2 {
namespace {
constexpr std::size_t kFft = 512;
constexpr std::size_t kFrame = 320;
constexpr std::size_t kHop = 160;

}  // namespace

std::size_t AudioFeatures::soft_tokens() const noexcept {
  std::size_t count = 0;
  // Each stride-2 convolution slices the mask [::2].
  for (std::size_t i = 0; i < mask.size(); i += 4)
    count += mask[i] != 0;
  return count;
}

bool ValidateAudioProcessor(const std::string& model_dir, std::string* error) {
  std::ifstream file(std::filesystem::path(model_dir) /
                     "processor_config.json");
  std::ostringstream contents;
  contents << file.rdbuf();
  try {
    const auto root = json::parse(contents.str());
    const auto* config = root.find("feature_extractor");
    const auto flag = [&](const char* name, bool expected) {
      const auto* value = config ? config->find(name) : nullptr;
      return value && value->is_bool() && value->as_bool() == expected;
    };
    const auto null = [&](const char* name) {
      const auto* value = config ? config->find(name) : nullptr;
      return value && value->is_null();
    };
    if (config && config->is_object() &&
        config->member_str("feature_extractor_type") ==
            "Gemma4AudioFeatureExtractor" &&
        config->member_size("sampling_rate") == kAudioSampleRate &&
        config->member_size("feature_size") == kAudioMelBins &&
        config->member_size("frame_length") == kFrame &&
        config->member_size("hop_length") == kHop &&
        config->member_size("fft_length") == kFft &&
        config->member_double("min_frequency", -1) == 0 &&
        config->member_double("max_frequency") == 8000 &&
        config->member_double("mel_floor") == 0.001 &&
        config->member_double("dither", -1) == 0 &&
        config->member_double("preemphasis", -1) == 0 &&
        config->member_double("input_scale_factor") == 1 &&
        config->member_double("padding_value", -1) == 0 &&
        config->member_str("padding_side") == "right" &&
        flag("fft_overdrive", false) && flag("preemphasis_htk_flavor", true) &&
        flag("return_attention_mask", true) && null("per_bin_mean") &&
        null("per_bin_stddev"))
      return true;
  } catch (const std::exception&) {
  }
  if (error)
    *error =
        "embedding_gemma2: unsupported or missing audio processor "
        "configuration";
  return false;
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
      padded + kFrame / 2 < kFrame + 1
          ? 0
          : (padded + kFrame / 2 - kFrame - 1) / kHop + 1;
  AudioFeatures result;
  result.values.resize(frames * kAudioMelBins, 0);
  result.mask.resize(frames, 0);
  static const audio::WindowedSpectrum<double> spectrum(kFrame, kFft);
  static const auto filters =
      audio::MelFilters<double>(kFft / 2 + 1, kAudioMelBins,
                                kAudioSampleRate / 2.0, audio::MelScale::Htk);
  for (std::size_t frame = 0; frame < frames; ++frame) {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("embedding audio preprocessing cancelled");
    if (frame * kHop + kFrame / 2 >= waveform.size())
      continue;
    result.mask[frame] = 1;
    std::array<std::complex<double>, kFft> fft{};
    std::array<double, kAudioMelBins> mel{};
    spectrum.Analyze(
        fft,
        [&](std::size_t j) {
          const auto sample = static_cast<std::ptrdiff_t>(frame * kHop + j) -
                              static_cast<std::ptrdiff_t>(kFrame / 2);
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
