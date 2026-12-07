#include "src/models/minimax_h3/video_entry.hpp"

#include "src/models/minimax_h3/generation.hpp"

namespace gufo::minimax_h3 {
namespace {
constexpr media::video::Alias aliases[]{
    {"minimax-h3", "", ""},
    {"minimax-h3-exact", "exact", "exact-512"},
    {"minimax-h3-fast", "fast", "fast-384"},
    {"minimax-h3-aggressive", "aggressive", "aggressive-320"},
    {"minimax-h3-dev", "dev", "development-256"},
    {"minimax-h3-fullres", "exact-1344x768", "exact-1344x768"}};
}
const media::video::Factory video_entry{
    aliases,
    ResolveGenerationPreset,
    ResolveDurationFrames,
    ValidateGenerationParameters,
    GenerationParametersJson,
    [](const std::filesystem::path& root, const std::filesystem::path& manifest,
       std::string* error) {
      return ModelInventory::Inspect(root, manifest, error).has_value();
    },
    [](const GenerationRequest& request, const CancellationToken* cancellation,
       GenerationProgress progress, void* opaque, std::string* report,
       std::string* error) {
      GenerationTelemetry telemetry;
      if (!GenerateTextVideo(request, cancellation, progress, opaque,
                             &telemetry, error))
        return false;
      *report = GenerationTelemetryJson(telemetry);
      return true;
    },
    []() -> std::filesystem::path {
      std::error_code error;
      if (std::filesystem::is_regular_file(GUFO_H3_SOURCE_MANIFEST, error))
        return GUFO_H3_SOURCE_MANIFEST;
      return GUFO_H3_INSTALLED_SOURCE_MANIFEST;
    }};
}  // namespace gufo::minimax_h3
