#ifndef GUFO_SERVER_INFERENCE_BACKEND_HPP_
#define GUFO_SERVER_INFERENCE_BACKEND_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/kv_cache_type.hpp"
#include "src/cli/serve/text_generation_backend.hpp"
#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/models/inkling2/dense_precision.hpp"
#include "src/models/qwen/dflash_policy.hpp"
#include "src/models/qwen38_flash_next/abliteration.hpp"
#include "src/models/qwen38_flash_next/hc_mode.hpp"

namespace gufo::hip {
class QwenGpuModel;
}

namespace gufo::models::deepseek_v4_flash {
class Model;
}

namespace gufo::models::qwen38_flash_next {
class Model;
}

namespace gufo::core {
class GgufReader;
}  // namespace gufo::core

namespace gufo::tokenization {
class QwenTokenizer;
}

namespace gufo::server {

class CollectionRunner;

enum class TextSpeculativeBackend : std::uint8_t {
  kDisabled,
  kDFlash,
  kDSpark,
  kMtp,  ///< Qwen MTP draft block
};

struct TextSpeculativeConfig {
  TextSpeculativeBackend backend{TextSpeculativeBackend::kDisabled};
  std::string draft_model_path;
  std::uint32_t max_draft_tokens{7};
  std::uint32_t min_draft_tokens{1};
  speculative::DFlashDraftPolicy dflash_policy{
      speculative::DFlashDraftPolicy::kAdaptive};
};

struct TextDiskCacheConfig {
  std::filesystem::path directory;
  std::size_t capacity_bytes{TextRunnerDiskCacheOptions::kDefaultCapacityBytes};
  /// Zero selects the automatic host RAM budget after session allocation.
  std::size_t staging_capacity_bytes{0};
  std::string model_artifact_fingerprint;
  std::string draft_model_artifact_fingerprint;
};

/// Thread-safe HTTP inference facade over shared immutable GPU model resources
/// and a bounded pool of request-owned executor sessions.
class InferenceBackend final : public TextGenerationBackend {
public:
  using TextGenerationBackend::chat;
  using TextGenerationBackend::complete;
  using TextGenerationBackend::start_chat;

  explicit InferenceBackend(std::string han_scale_extra_token = {});
  ~InferenceBackend() override;

  InferenceBackend(const InferenceBackend&) = delete;
  InferenceBackend& operator=(const InferenceBackend&) = delete;
  InferenceBackend(InferenceBackend&&) = delete;
  InferenceBackend& operator=(InferenceBackend&&) = delete;

  /// Loads weights from a GGUF file. Returns false and sets *error on failure.
  /// `enable_yarn` opts Flash-Next into static YaRN, required for (and only
  /// accepted with) a `max_context` above its native context. An empty
  /// `kv_cache_type` selects the model's default KV storage. `hc_mode` is
  /// Flash-Next's `--hc-mode` (empty: fp16); other models reject it.
  /// `recurrent_state` is `--recurrent-state` (empty: fp32).
  /// `inkling_dense_precision` is Inkling 2 Mini's
  /// `--inkling-dense-precision` (empty: stored); other models reject it.
  bool load(
      const std::string& model_path, std::string* error,
      std::uint32_t max_context = 0, std::size_t session_count = 1,
      TextPrefillPolicy prefill_policy = {},
      TextSchedulerPolicy scheduler_policy = {},
      const TextSpeculativeConfig& speculative_config = {},
      const TextDiskCacheConfig& disk_cache_config = {},
      const std::string& vision_model_path = {},
      TextRunnerCacheOptions cache_config = {}, bool enable_yarn = false,
      std::optional<cli::KvCacheType> kv_cache_type = std::nullopt,
      const std::string& abliteration_profiles = {},
      std::optional<models::qwen38_flash_next::HcMode> hc_mode = std::nullopt,
      std::optional<hip::QwenRecurrentStateStorage> recurrent_state =
          std::nullopt,
      std::optional<models::inkling2::DensePrecision> inkling_dense_precision =
          std::nullopt);

#if defined(ENGINE_ENABLE_HIP)
  /// Installs a previously loaded model without duplicating mapped weights.
  bool load(std::shared_ptr<const hip::QwenGpuModel> model, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerCacheOptions cache_config = {},
            hip::QwenExecutionPolicy execution_policy =
                hip::QwenExecutionPolicy::Production());

  /// Installs a previously loaded DeepSeek model with request-owned sessions.
  bool load(std::shared_ptr<models::deepseek_v4_flash::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerCacheOptions cache_config = {});

  /// Installs a previously loaded Qwen3.8-Flash-Next model with
  /// request-owned sessions, the model's tokenizer, and host-memory
  /// continuation snapshots.
  bool load(std::shared_ptr<models::qwen38_flash_next::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerCacheOptions cache_config = {});
#endif

  /// Stable model identifier used in API responses.
  [[nodiscard]] std::string model_id() const override;
  [[nodiscard]] std::vector<std::string> model_ids() const override;
  [[nodiscard]] bool ready() const override;
  [[nodiscard]] bool device_lost() const override;
  [[nodiscard]] bool supports_images() const override;
  [[nodiscard]] bool replays_turn_blocks() const override;
  [[nodiscard]] std::vector<AbliterationInfo> abliteration_profiles()
      const override;
  [[nodiscard]] bool supports_han_scale() const override;
  [[nodiscard]] bool supports_typical_acceptance() const override;
  [[nodiscard]] std::shared_ptr<const sampling::LogitBiasCatalog>
  logit_bias_catalog() const override;
  /// Loads the logit-bias profiles (*.json) in `directory` against the
  /// loaded model's vocabulary (`--logit-bias-profiles`). Returns false and
  /// sets *error for an invalid profile or a model whose samplers cannot
  /// apply them.
  bool load_logit_bias_profiles(const std::filesystem::path& directory,
                                std::string* error);
  /// `--allow-profile-updates`: Flash-Next reserves device rows for runtime
  /// abliteration profile updates. Call before load.
  void set_profile_updates(bool enabled);
  /// `--collect-dir`: in-server activation collection on the loaded
  /// Qwen3.8-Flash-Next model (low-priority scheduler work); null for other
  /// models. Call after load.
  [[nodiscard]] std::shared_ptr<CollectionRunner> collection_runner() const;
  AbliterationInfo put_abliteration_profile(std::string_view name,
                                            std::string_view body) override;
  AbliterationInfo delete_abliteration_profile(std::string_view name) override;
  sampling::LogitBiasProfile put_logit_bias_profile(
      std::string_view name, std::string_view body) override;
  sampling::LogitBiasProfile delete_logit_bias_profile(
      std::string_view name) override;
  [[nodiscard]] bool supports_scoring() const override;
  [[nodiscard]] bool supports_continue_final_message() const override;
  [[nodiscard]] std::string hc_mode() const override;
  [[nodiscard]] std::string model_path() const override;
  [[nodiscard]] std::string build_info() const override;
  [[nodiscard]] SamplingDefaults sampling_defaults() const override;
  [[nodiscard]] std::uint32_t max_context() const override;
  [[nodiscard]] std::vector<SessionState> session_states() const override;
  [[nodiscard]] ReasoningOptions reasoning_defaults() const override;
  [[nodiscard]] InitialOutputState initial_output_state(
      const ChatRequest& request) const override;
  /// The first name is primary; the rest are additional served names.
  void set_model_ids(std::vector<std::string> model_ids);
  void set_served_artifact(const std::string& model_path,
                           const std::string& build_info);
  void set_sampling_defaults(std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling,
                             sampling::SamplingOverrides supplied =
                                 sampling::SamplingOverrides::All());
  void set_reasoning_defaults(const ReasoningOptions& reasoning);

  /// Plain text completion (no chat framing).
  Result complete(std::string_view prompt, std::size_t max_tokens,
                  const sampling::SamplingConfig& sampling,
                  const CancellationCheck& is_cancelled = {},
                  const TokenCallback& on_token = {},
                  std::string_view client_id = "anonymous",
                  const std::vector<std::string>& stop_sequences = {},
                  bool cache_prompt = true, bool cache_persist = true) override;

  /// Framed chat conversation; returns the assistant reply.
  Result chat(const ChatRequest& request, std::size_t max_tokens,
              const sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled = {},
              const TokenCallback& on_token = {}) override;

  std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {},
      bool stream_output = false) override;

  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false,
      bool ignore_eos = false, std::string_view client_id = "anonymous",
      const std::vector<std::string>& stop_sequences = {},
      bool return_progress = false, bool cache_prompt = true,
      bool cache_persist = true) override;

  Result chat(const std::vector<tokenization::ChatMessage>& messages,
              std::size_t max_tokens, const sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled = {});

  /// Token count of raw text (no generation).
  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override;

  /// Prompt tokens of a chat request as generation would prepare them.
  [[nodiscard]] std::optional<std::size_t> count_chat_tokens(
      const ChatRequest& request) const override;

  /// Prompt text of a chat request as generation would render it.
  [[nodiscard]] std::optional<std::string> render_chat_prompt(
      const ChatRequest& request) const override;

  /// Token ids of raw text, as complete() tokenizes a prompt.
  [[nodiscard]] std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view text) const override;

private:
#if defined(ENGINE_ENABLE_HIP)
  /// The inkling2_loop branch of load(): Inkling 2 Mini through its runner
  /// (src/models/inkling2), the component cache and the scheduler.
  bool LoadInkling2(std::shared_ptr<const core::GgufReader> reader,
                    const std::string& model_path, std::string* error,
                    std::uint32_t max_context, std::size_t session_count,
                    TextPrefillPolicy prefill_policy,
                    TextSchedulerPolicy scheduler_policy,
                    const TextSpeculativeConfig& speculative_config,
                    TextDiskCacheConfig disk_cache_config,
                    const std::string& vision_model_path,
                    TextRunnerCacheOptions cache_config,
                    std::optional<cli::KvCacheType> kv_cache_type,
                    models::inkling2::DensePrecision dense_precision);
  /// Publishes `profiles` on the Flash-Next model between scheduler steps,
  /// then the /props summaries. Throws ProfileUpdateError.
  void ApplyAbliterationProfiles(
      const models::qwen38_flash_next::AbliterationProfileSet& profiles,
      std::string_view action, std::string_view name);
  /// Swaps in a new catalog of `profiles` (an empty combination cache).
  void ReplaceLogitBiasProfiles(
      std::vector<sampling::LogitBiasProfile> profiles, std::string_view action,
      std::string_view name);
#endif
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#if defined(ENGINE_ENABLE_HIP)
/// The serving text runner of a loaded Flash-Next model, autoregressive and
/// without persistence (model tests drive TextRunnerPool with it).
[[nodiscard]] std::shared_ptr<TextModelRunner> CreateQwenFlashNextTextRunner(
    std::shared_ptr<models::qwen38_flash_next::Model> model,
    std::uint32_t max_context);
#endif

}  // namespace gufo::server

#endif  // GUFO_SERVER_INFERENCE_BACKEND_HPP_
