#ifndef GUFO_CORE_MEDIA_TRANSCRIPTION_HPP_
#define GUFO_CORE_MEDIA_TRANSCRIPTION_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::media {

struct TranscriptionRequest {
  std::span<const std::byte> wav;
  std::string context;
  std::optional<std::string> language;
  std::size_t max_new_tokens{256};
  /// Alternative to WAV for live sessions: normalized mono audio at 16 kHz.
  /// Exactly one audio source must be supplied.
  std::span<const float> pcm16k;
  /// Cumulative UTF-8 transcript, called during generation. Returning false
  /// cancels the operation; the view is valid only during the callback.
  std::function<bool(std::string_view)> on_text;
};

struct TranscriptionTimings {
  double decode_audio_ms{0.0};
  double feature_extraction_ms{0.0};
  double audio_encoder_ms{0.0};
  double text_decoder_ms{0.0};
  double total_ms{0.0};
};

struct TranscriptionResult {
  std::string language;
  std::string text;
  std::string decoded;
  std::vector<std::uint32_t> generated_ids;
  std::uint32_t sample_rate{16000};
  std::size_t audio_samples{0};
  std::size_t mel_frames{0};
  std::size_t audio_tokens{0};
  std::size_t prompt_tokens{0};
  std::size_t chunks{0};
  TranscriptionTimings timings;
};

using CancellationCheck = std::function<bool()>;

using Transcriber =
    std::function<bool(const TranscriptionRequest&, const CancellationCheck&,
                       TranscriptionResult*, std::string*)>;

struct TranscriptionFactory {
  std::string_view model_id;
  bool (*accepts)(const std::string& path);
  Transcriber (*open)(const std::string& path, std::size_t context,
                      std::string* error);
};

std::span<const TranscriptionFactory> TranscriptionEntries();
// With an injected runner there may be no artifact. Its default metadata
// comes from the modality's default entry.
const TranscriptionFactory* FindTranscriptionFactory(
    const std::filesystem::path& path, bool validate, std::string* error);

}  // namespace gufo::media

#endif  // GUFO_CORE_MEDIA_TRANSCRIPTION_HPP_
