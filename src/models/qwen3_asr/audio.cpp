#include "src/models/qwen3_asr/audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/families/audio/spectrum.hpp"

namespace gufo::models::qwen3_asr {
namespace {

constexpr std::uint32_t kMaximumSeconds = 30U * 60U;
constexpr std::size_t kFrequencyBins = kAudioFftSize / 2U + 1U;
constexpr std::size_t kCenterPadding = kAudioFftSize / 2U;
constexpr std::size_t kAudioChunkFrames = 100U;
constexpr std::size_t kAudioChunkTokens = 13U;

/// Splits `count` items across the available cores and runs `body(begin, end)`
/// on each contiguous range. Ranges never overlap and each range keeps its
/// items in ascending order, so any per-item computation stays bit-identical to
/// the serial loop.
template<typename Body>
void ForEachRange(std::size_t count, const Body& body) {
  const unsigned int cores = std::max(1U, std::thread::hardware_concurrency());
  const std::size_t workers =
      std::min<std::size_t>(cores, std::max<std::size_t>(1U, count));
  if (workers <= 1U) {
    body(0U, count);
    return;
  }
  const std::size_t span = (count + workers - 1U) / workers;
  std::vector<std::thread> threads;
  threads.reserve(workers - 1U);
  for (std::size_t worker = 1U; worker < workers; ++worker) {
    const std::size_t begin = worker * span;
    if (begin >= count) {
      break;
    }
    threads.emplace_back([&body, begin, end = std::min(begin + span, count)] {
      body(begin, end);
    });
  }
  body(0U, std::min(span, count));
  for (std::thread& thread : threads) {
    thread.join();
  }
}

}  // namespace

bool DecodeWav(std::span<const std::byte> bytes, AudioBuffer* output,
               std::string* error) {
  constexpr media::WavInput input{
      .maximum_seconds = kMaximumSeconds,
      .allow_wide_pcm = true,
      .null_output = "Qwen3-ASR audio output must not be null",
      .invalid_header = "Qwen3-ASR input must be a RIFF WAV",
      .truncated = "Qwen3-ASR WAV is truncated",
      .invalid_format_chunk = "Qwen3-ASR WAV fmt chunk is invalid",
      .unsupported_format = "Qwen3-ASR WAV format is unsupported",
      .unsupported_samples =
          "Qwen3-ASR supports PCM16/24/32 or float32 interleaved WAV",
      .too_long = "Qwen3-ASR WAV must be at most 30 minutes",
      .nonfinite_samples = "Qwen3-ASR WAV contains non-finite samples",
  };
  return media::DecodeWav(bytes, input, output, error);
}

LogMelFeatures ComputeLogMelFeatures(std::span<const float> waveform) {
  if (waveform.size() <= kCenterPadding) {
    throw std::invalid_argument(
        "Qwen3-ASR input is too short for reflected STFT padding");
  }
  if (waveform.size() >
      static_cast<std::size_t>(kMaximumSeconds) * kAudioSampleRate) {
    throw std::length_error("Qwen3-ASR input must be at most 30 minutes");
  }
  if (!std::all_of(waveform.begin(), waveform.end(),
                   [](float value) { return std::isfinite(value); })) {
    throw std::invalid_argument("Qwen3-ASR input contains non-finite samples");
  }

  const auto padded = audio::ReflectPad(waveform, kCenterPadding);
  const std::size_t stft_frames =
      1U + (padded.size() - kAudioFftSize) / kAudioHopLength;
  // WhisperFeatureExtractor intentionally drops the final centered STFT bin.
  const std::size_t frames = stft_frames - 1U;
  // The windowed DFT is the dominant cost of the request's CPU work: 201 bins
  // times 400 samples per frame, times about a hundred frames per audio second.
  // Frames are independent and each frame keeps its own accumulation order, so
  // spreading them across cores is bit-identical to the serial loop.
  std::vector<float> power(kFrequencyBins * frames, 0.0F);
  static const audio::WindowedSpectrum<double> spectrum(kAudioFftSize,
                                                        kAudioFftSize);
  ForEachRange(frames, [&](std::size_t begin, std::size_t end) {
    for (std::size_t frame = begin; frame < end; ++frame) {
      spectrum.Analyze(
          {},
          [&](std::size_t i) { return padded[frame * kAudioHopLength + i]; },
          [&](std::size_t bin, std::complex<double> x) {
            power[bin * frames + frame] = static_cast<float>(std::norm(x));
          });
    }
  });
  static const auto filters = audio::MelFilters<double, float>(
      kFrequencyBins, kAudioMelBins, kAudioSampleRate / 2.0,
      audio::MelScale::Slaney);
  LogMelFeatures result;
  result.frames = frames;
  result.values.resize(kAudioMelBins * frames);
  // Mel bands are independent too, and the running maximum is
  // order-independent, so each worker keeps a private maximum that is combined
  // afterwards.
  std::vector<float> worker_maxima(kAudioMelBins,
                                   -std::numeric_limits<float>::infinity());
  ForEachRange(kAudioMelBins, [&](std::size_t begin, std::size_t end) {
    for (std::size_t mel = begin; mel < end; ++mel) {
      float band_maximum = -std::numeric_limits<float>::infinity();
      for (std::size_t frame = 0; frame < frames; ++frame) {
        const float sum = audio::ProjectMelBand<float>(
            filters.data() + mel, kAudioMelBins, power.data() + frame, frames,
            kFrequencyBins);
        const float value = std::log10(std::max(sum, 1.0e-10F));
        result.values[mel * frames + frame] = value;
        band_maximum = std::max(band_maximum, value);
      }
      worker_maxima[mel] = band_maximum;
    }
  });
  float maximum = -std::numeric_limits<float>::infinity();
  for (const float value : worker_maxima) {
    maximum = std::max(maximum, value);
  }
  const float floor = maximum - 8.0F;
  for (float& value : result.values) {
    value = (std::max(value, floor) + 4.0F) / 4.0F;
  }
  return result;
}

std::size_t AudioEmbeddingTokenCount(std::size_t feature_frames) {
  if (feature_frames == 0U) {
    throw std::invalid_argument(
        "Qwen3-ASR audio token count requires log-mel frames");
  }
  const std::size_t chunks = 1U + (feature_frames - 1U) / kAudioChunkFrames;
  const std::size_t tail_frames =
      feature_frames - (chunks - 1U) * kAudioChunkFrames;
  const std::size_t tail_tokens = (tail_frames + 7U) / 8U;
  if (chunks - 1U > (std::numeric_limits<std::size_t>::max() - tail_tokens) /
                        kAudioChunkTokens) {
    throw std::overflow_error("Qwen3-ASR audio token count overflow");
  }
  return (chunks - 1U) * kAudioChunkTokens + tail_tokens;
}

std::size_t AudioSamplesForTokenBudget(std::size_t tokens) {
  if (tokens == 0) {
    return 0;
  }
  std::size_t low = 0;
  std::size_t high = 1200 * kAudioSampleRate / kAudioHopLength;
  while (low < high) {
    const std::size_t middle = low + (high - low + 1) / 2;
    if (AudioEmbeddingTokenCount(middle) <= tokens) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }
  return std::min<std::size_t>((low + 1) * kAudioHopLength - 1,
                               1200 * kAudioSampleRate);
}

std::vector<AudioChunk> SplitAudio(std::span<const float> waveform,
                                   std::size_t maximum_samples) {
  if (!waveform.empty() && waveform.size() <= maximum_samples)
    return {{0, waveform.size()}};
  if (waveform.empty() || maximum_samples < kAudioSampleRate / 2) {
    throw std::invalid_argument("Qwen3-ASR audio chunk capacity is too small");
  }
  std::vector<AudioChunk> chunks;
  std::size_t offset = 0;
  const std::size_t search =
      std::min<std::size_t>(5 * kAudioSampleRate, maximum_samples / 4);
  constexpr std::size_t window = kAudioSampleRate / 10;
  while (waveform.size() - offset > maximum_samples) {
    const std::size_t right = offset + maximum_samples;
    const std::size_t left = right - 2 * search;
    double sum = 0;
    for (std::size_t i = left; i < left + window; ++i) {
      sum += std::abs(waveform[i]);
    }
    double minimum = sum;
    std::size_t best = left;
    for (std::size_t i = left + window; i < right; ++i) {
      sum += static_cast<double>(std::abs(waveform[i])) -
             std::abs(waveform[i - window]);
      if (sum < minimum) {
        minimum = sum;
        best = i - window + 1;
      }
    }
    std::size_t boundary = best;
    for (std::size_t i = best + 1; i < best + window; ++i) {
      if (std::abs(waveform[i]) < std::abs(waveform[boundary])) {
        boundary = i;
      }
    }
    chunks.push_back({offset, boundary - offset});
    offset = boundary;
  }
  chunks.push_back({offset, waveform.size() - offset});
  return chunks;
}

}  // namespace gufo::models::qwen3_asr
