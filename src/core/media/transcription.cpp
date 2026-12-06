#include "src/core/media/transcription.hpp"

namespace gufo::media {
const TranscriptionFactory* FindTranscriptionFactory(
    const std::filesystem::path& path, bool validate, std::string* error) {
  for (const auto& entry : TranscriptionEntries())
    if (!validate || entry.accepts(path.string()))
      return &entry;
  if (error)
    *error = "no supported transcription model at " + path.string();
  return nullptr;
}
}  // namespace gufo::media
