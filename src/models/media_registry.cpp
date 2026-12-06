#include "src/core/media/embedding.hpp"
#include "src/core/media/image_generation.hpp"
#include "src/core/media/synthesis.hpp"
#include "src/core/media/video.hpp"
#include "src/models/qwen3_asr/transcription_entry.hpp"

namespace gufo::models::qwen3_tts {
extern const media::SynthesisFactory synthesis_entry;
}
namespace gufo::media {
std::span<const SynthesisFactory> SynthesisEntries() {
  static const SynthesisFactory entries[]{models::qwen3_tts::synthesis_entry};
  return entries;
}

std::span<const TranscriptionFactory> TranscriptionEntries() {
  static constexpr TranscriptionFactory entries[]{
      models::qwen3_asr::transcription_entry};
  return entries;
}
}  // namespace gufo::media

namespace gufo::models::qwen_image_21 {
extern const media::image::Factory image_entry;
}
namespace gufo::media::image {
std::span<const Factory> Entries() {
  static const Factory entries[]{models::qwen_image_21::image_entry};
  return entries;
}
}  // namespace gufo::media::image

namespace gufo::models::embedding_gemma2 {
extern const server::EmbeddingModelFactory embedding_entry;
}
namespace gufo::server {
std::span<const EmbeddingModelFactory> EmbeddingEntries() {
  static const EmbeddingModelFactory entries[]{
      models::embedding_gemma2::embedding_entry};
  return entries;
}
}  // namespace gufo::server

namespace gufo::minimax_h3 {
extern const media::video::Factory video_entry;
}
namespace gufo::media::video {
std::span<const Factory> Entries() {
  static const Factory entries[]{minimax_h3::video_entry};
  return entries;
}
}  // namespace gufo::media::video
