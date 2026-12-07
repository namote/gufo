#pragma once
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>
namespace gufo::media::video {
struct GenerationParameters {
  std::string preset;
  int internal_width{0};
  int internal_height{0};
  int output_width{0};
  int output_height{0};
  int frames{0};
  int evaluations{0};
  int active_blocks{0};
  int reuse_interval{0};
  bool row_parallel_attention{true};
  bool decode_audio{true};
  bool mux{true};
  std::vector<int> selected_frames;
};

struct GenerationRequest {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::filesystem::path output_path;
  std::filesystem::path frames_directory;
  std::filesystem::path latents_directory;
  std::string prompt;
  std::uint64_t seed{0};
  GenerationParameters parameters;
};

using GenerationProgress = void (*)(std::string_view phase, int completed,
                                    int total, void* opaque);

class CancellationToken {
public:
  void Cancel() noexcept { cancelled_.store(true, std::memory_order_release); }
  [[nodiscard]] bool IsCancelled() const noexcept {
    return cancelled_.load(std::memory_order_acquire);
  }

private:
  std::atomic<bool> cancelled_{false};
};

using Generate = bool(const GenerationRequest&, const CancellationToken*,
                      GenerationProgress, void*, std::string* telemetry_json,
                      std::string* error);
struct Alias {
  std::string_view model;
  std::string_view preset;
  std::string_view canonical_preset;
};
struct Factory {
  std::span<const Alias> aliases;
  std::optional<GenerationParameters> (*preset)(std::string_view, std::string*);
  std::optional<int> (*duration)(std::string_view, std::string*);
  bool (*validate)(const GenerationParameters&, std::string*);
  std::string (*parameters_json)(const GenerationParameters&, std::uint64_t,
                                 std::string_view);
  bool (*inspect)(const std::filesystem::path&, const std::filesystem::path&,
                  std::string*);
  Generate* generate;
  std::filesystem::path (*default_source_manifest)(){};
  const Alias* FindAlias(std::string_view model) const {
    for (const auto& alias : aliases)
      if (alias.model == model)
        return &alias;
    return nullptr;
  }
};
std::span<const Factory> Entries();
}  // namespace gufo::media::video
