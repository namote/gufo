#ifndef GUFO_CORE_TEXT_MODEL_REGISTRY_HPP_
#define GUFO_CORE_TEXT_MODEL_REGISTRY_HPP_

#include <filesystem>
#include <future>
#include <map>
#include <span>

#include "src/core/adapt/lora_registry.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/speculative/draft_policy.hpp"
#include "src/core/text/benchmark.hpp"
#include "src/core/text/model_option.hpp"
#include "src/core/text/profile.hpp"
#include "src/core/text/storage.hpp"
#include "src/core/text/text_model_runner.hpp"
#include "src/core/text_sampling_defaults.hpp"

namespace gufo::tokenization {
struct BlockToolDialect;
}

namespace gufo::server {

enum class TextSpeculativeBackend : std::uint8_t {
  kDisabled,
  kDFlash,
  kDSpark,
  kMtp,
};

struct TextSpeculativeConfig {
  TextSpeculativeBackend backend{TextSpeculativeBackend::kDisabled};
  std::string draft_model_path;
  std::uint32_t max_draft_tokens{core::speculative::kDefaultDraftTokens};
  std::uint32_t min_draft_tokens{1};
  core::speculative::WidthMode width_mode{
      core::speculative::WidthMode::kAdaptive};
};

struct TextDiskCacheConfig {
  std::filesystem::path directory;
  std::size_t capacity_bytes{TextRunnerDiskCacheOptions::kDefaultCapacityBytes};
  std::string model_artifact_fingerprint;
  std::string draft_model_artifact_fingerprint;
};

struct TextModelSpec {
  std::string path;
  std::uint32_t max_context{};
  std::size_t session_count{1};
  TextSpeculativeConfig speculative_config;
  TextDiskCacheConfig disk_cache_config;
  std::string vision_model_path;
  std::size_t kv_pool_bytes{};
  bool enable_yarn{};
  std::optional<cli::KvCacheType> kv_cache_type;
  std::string abliteration_profiles;
  std::optional<cli::RecurrentStateType> recurrent_state;
  std::map<std::string, std::string> model_options;
  std::vector<adapt::LoraSpec> lora;
  bool profile_updates{};
  bool cpu{};
  bool standalone{};
  bool uses_chat_template{true};
  std::optional<bench::Workload> benchmark;
};

class CollectionRunner;
using BetweenSteps = std::function<void(std::function<void()>)>;
using WhenIdle = std::function<std::future<void>(std::function<void()>)>;

struct LoadedTextModel {
  std::shared_ptr<TextModelRunner> runner;
  sampling::TextModelPreset preset{sampling::TextModelPreset::kUnspecified};
  bool supports_images{};
  bool supports_typical_acceptance{};
  bool supports_logit_bias{};
  std::string hc_mode;
  std::function<int()> benchmark;
  std::vector<AbliterationInfo> abliteration;
  std::shared_ptr<const adapt::LoraRegistry> loras;
  std::function<std::shared_ptr<CollectionRunner>(WhenIdle, BetweenSteps)>
      collection;
  std::function<std::vector<AbliterationInfo>(
      std::string_view, std::optional<std::string_view>, const BetweenSteps&)>
      update_profiles;
};

using TextModelReader = std::shared_ptr<const core::GgufReader>;
using TextModelBuilder =
    std::function<bool(const TextModelSpec&, LoadedTextModel&, std::string*)>;

struct TextModelFactory {
  cli::TextModelKv storage;
  std::string_view native_type;
  std::unique_ptr<core::GgufReader> (*open_native)(const std::filesystem::path&,
                                                   std::string*){};
  std::span<const TextModelOption> options;
  bool allow_unsized{};
  const tokenization::BlockToolDialect* block_tool_dialect{};
  bool (*load_cpu)(TextModelReader, const TextModelSpec&, LoadedTextModel&,
                   std::string*){};
  bool (*load)(TextModelReader, const TextModelSpec&, LoadedTextModel&,
               std::string*){};
};

std::span<const TextModelFactory> TextModelEntries();
const tokenization::BlockToolDialect* FindBlockToolDialect();
const TextModelFactory* FindTextModelFactory(std::string_view architecture);

}  // namespace gufo::server

#endif  // GUFO_CORE_TEXT_MODEL_REGISTRY_HPP_
