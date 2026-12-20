#include "src/cli/serve/inference_backend.hpp"

#include <chrono>
#include <limits>
#include <mutex>

#include "src/cli/serve/stop_sequences.hpp"
#include "src/core/han_script.hpp"
#include "src/core/logging.hpp"
#include "src/core/text/model_load.hpp"

namespace gufo::server {
namespace {
using Clock = std::chrono::steady_clock;
#if defined(ENGINE_ENABLE_HIP)
// The Han tokens (--han-scale) of a runner whose samplers apply them, built
// once from the vocabulary while the model loads.
std::shared_ptr<const sampling::TokenSet> PrepareHanTokens(
    const TextModelRunner& runner, std::string_view extra_token) {
  const auto started = Clock::now();
  auto set = sampling::BuildHanTokens(
      runner.VocabularySize(),
      [&](sampling::TokenId token) {
        const TextRunnerToken id = token;
        return runner.Decode(std::span(&id, 1));
      },
      extra_token);
  using Milliseconds = std::chrono::duration<double, std::milli>;
  Logger::Info(
      "loader",
      "event=han_tokens_prepared vocabulary_tokens=" +
          std::to_string(runner.VocabularySize()) +
          " han_tokens=" + std::to_string(set->count) + " prepare_ms=" +
          std::to_string(Milliseconds(Clock::now() - started).count()));
  return set;
}

// The reasoning phase a request that starts reasoning tracks: its token
// budget, or, when only the Han scale's answer scope, a phase-dependent
// logit bias, typical acceptance (exact while reasoning) or the loop guard
// (which closes a looping reasoning block) needs that phase, an unlimited
// budget that marks where reasoning ends and forces only for the loop guard.
std::shared_ptr<const sampling::ReasoningBudget> RequestReasoning(
    const ChatRequest& request, const sampling::SamplingConfig& sampling,
    const std::shared_ptr<const sampling::TokenSet>& han_tokens,
    const TextModelRunner& runner, std::span<const TextRunnerToken> prompt,
    OutputPhase initial) {
  const auto build = [&](std::size_t tokens) {
    auto budget = runner.BuildReasoningBudget(tokens, prompt, initial,
                                              sampling.loop_guard);
    if (budget && request.continue_final_message) {
      auto resumed = std::make_shared<sampling::ReasoningBudget>(*budget);
      resumed->prompt_is_continuation = true;
      return std::shared_ptr<const sampling::ReasoningBudget>(
          std::move(resumed));
    }
    return budget;
  };
  if (request.reasoning.budget_tokens)
    return build(*request.reasoning.budget_tokens);
  if ((sampling.han_scale_scope == sampling::HanScaleScope::kAnswer &&
       sampling.han_scale != 1.0F && han_tokens && han_tokens->count != 0) ||
      (sampling.logit_bias && sampling.logit_bias->phase_dependent()) ||
      (sampling.typical_acceptance && sampling.uses_random_sampling()) ||
      // Greedy too: a tracked phase leaves the unmodified-argmax paths, a
      // cost only requests with the guard on pay.
      sampling.loop_guard)
    return build(sampling::ReasoningBudget::kUnlimited);
  return nullptr;
}
#endif
}  // namespace
struct InferenceBackend::Impl {
  std::string han_scale_extra_token;
  /// Serializes runtime profile updates.
  std::mutex update_mutex;
#if defined(ENGINE_ENABLE_HIP)
  struct State : LoadedTextModel {
    std::shared_ptr<TextGenerationScheduler> scheduler;
    std::string model_id;
    std::vector<std::string> extra_model_ids;
    SamplingDefaults sampling_defaults;
    std::uint32_t max_context{0};
    /// The runner's Han tokens; null where its samplers ignore han_scale.
    std::shared_ptr<const sampling::TokenSet> han_tokens;
    /// The runner's logit-bias profiles (none until
    /// load_logit_bias_profiles); null where its samplers ignore them.
    std::shared_ptr<const sampling::LogitBiasCatalog> logit_bias;
    ReasoningOptions reasoning_defaults;
    ChatCapabilities chat;
    std::vector<adapt::LoraChoice> default_lora;
    std::string model_path;
    std::string build_info;

    /// The sampling the runner applies: typical acceptance stays on only
    /// where verification uses it, so traces report what /props reports.
    [[nodiscard]] sampling::SamplingConfig Applied(
        sampling::SamplingConfig config) const {
      config.typical_acceptance =
          config.typical_acceptance && supports_typical_acceptance;
      // Without a set the scale stays inactive (SamplingConfig::han_bias).
      config.han_tokens = han_tokens;
      return config;
    }
  };

  class ScheduledGenerationRequest final : public GenerationRequest {
  public:
    ScheduledGenerationRequest(
        std::shared_ptr<const State> model_state,
        TextGenerationScheduler::Request scheduled_request,
        InitialOutputState initial = InitialOutputState::kContent,
        std::optional<tokenization::ToolFormat> tool_format = {})
        : state_(std::move(model_state)),
          request_(std::move(scheduled_request)),
          initial_(initial),
          tool_format_(tool_format) {
      if (initial == InitialOutputState::kReasoning)
        if (const auto tags = state_->scheduler->runner().ReasoningBudgetTags();
            !tags.ends.empty())
          reasoning_end_ =
              state_->scheduler->runner().TokenizeMarkup(tags.ends.front());
    }

    Result Wait(const TokenCallback& on_token,
                const ProgressCallback& on_progress,
                const StartCallback& on_start) override {
      auto result = request_.Wait(on_token, on_progress, on_start);
      if (const auto counted = state_->scheduler->runner().CountReasoningTokens(
              result.tokens, initial_))
        result.reasoning_tokens = *counted;
      else if (!reasoning_end_.empty()) {
        const auto end =
            std::search(result.tokens.begin(), result.tokens.end(),
                        reasoning_end_.begin(), reasoning_end_.end());
        result.reasoning_tokens =
            static_cast<std::size_t>(end - result.tokens.begin());
      }
      return result;
    }

    void Cancel() noexcept override { request_.Cancel(); }

    std::optional<tokenization::ToolFormat> ToolFormat() const override {
      return tool_format_;
    }

  private:
    std::shared_ptr<const State> state_;
    TextGenerationScheduler::Request request_;
    InitialOutputState initial_;
    std::vector<TextRunnerToken> reasoning_end_;
    const std::optional<tokenization::ToolFormat> tool_format_;
  };

  [[nodiscard]] std::shared_ptr<const State> Snapshot() const {
    const std::lock_guard<std::mutex> lock(state_mutex);
    return state;
  }

  Result GenerateScheduled(
      std::shared_ptr<const State> current,
      std::vector<TextRunnerToken> prompt_tokens,
      Clock::time_point request_start, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, const TokenCallback& on_token,
      std::string client_id,
      std::shared_ptr<const TextPromptContext> context = {},
      bool cache_prompt = true, std::size_t cache_prefix_tokens = 0,
      const std::vector<std::string>& stop_sequences = {},
      InitialOutputState initial = InitialOutputState::kContent,
      std::size_t system_prefix_tokens = 0, bool cache_persist = true,
      std::string stop_prefix = {}, bool chat_template = false,
      bool align_live_frontier = true) const {
    Result result;
    result.prompt_tokens = prompt_tokens.size();
    result.client_id = client_id.empty() ? "anonymous" : client_id;
    if (current == nullptr || prompt_tokens.empty()) {
      return result;
    }
    if (is_cancelled && is_cancelled()) {
      result.cancelled = true;
      return result;
    }

    auto request = current->scheduler->Submit(
        std::move(prompt_tokens), max_tokens, current->Applied(sampling),
        is_cancelled, static_cast<bool>(on_token),
        TextRequestMetadata{
            .client_id = std::move(client_id),
            .deadline = std::nullopt,
            .request_start = request_start,
            .prompt_context = std::move(context),
            .cache_prompt = cache_prompt,
            .cache_persist = cache_persist,
            .cache_prefix_tokens = cache_prefix_tokens,
            .system_prefix_tokens = system_prefix_tokens,
            .stop_sequences = stop_sequences,
            .stop_prefix = std::move(stop_prefix),
            .chat_template = chat_template,
            .align_live_frontier = align_live_frontier,
            .initial_phase = initial,
        });
    ScheduledGenerationRequest generation(std::move(current),
                                          std::move(request), initial);
    return generation.Wait(on_token, {}, {});
  }

  /// A `score_assistant` request: prefill the prompt, then score the final
  /// assistant content (TextRequestMetadata::score_tokens).
  std::shared_ptr<GenerationRequest> StartScoring(
      std::shared_ptr<const State> current, const ChatRequest& request,
      Clock::time_point request_start, const CancellationCheck& is_cancelled,
      bool stream_output) const {
    if (stream_output)
      throw std::invalid_argument("score_assistant does not support streaming");
    if (request.abliteration && current->abliteration.empty())
      throw std::invalid_argument(
          "abliteration profile is not available on this backend");
    const auto& runner = current->scheduler->runner();
    if (!runner.SupportsScoring())
      throw std::invalid_argument("model does not support score_assistant");
    auto scoring = runner.PrepareScoring(request);
    const std::size_t system_prefix_tokens =
        request.cache_prompt ? scoring.prompt.system_prefix_tokens : 0;
    const auto count = scoring.answer.size();
    auto scheduled = current->scheduler->Submit(
        std::move(scoring.prompt.tokens), count, sampling::SamplingConfig{},
        is_cancelled, false,
        TextRequestMetadata{
            .client_id =
                request.client_id.empty() ? "anonymous" : request.client_id,
            .deadline = std::nullopt,
            .request_start = request_start,
            .prompt_context = std::move(scoring.prompt.context),
            .cache_prompt = request.cache_prompt,
            .cache_persist = false,
            .cache_prefix_tokens = scoring.prompt.cache_prefix_tokens,
            .system_prefix_tokens = system_prefix_tokens,
            .score_tokens = std::move(scoring.answer),
        });
    return std::make_shared<ScheduledGenerationRequest>(std::move(current),
                                                        std::move(scheduled));
  }

  mutable std::mutex state_mutex;
  std::shared_ptr<const State> state;
#endif
};

InferenceBackend::InferenceBackend(std::string han_scale_extra_token)
    : impl_(std::make_unique<Impl>()) {
  impl_->han_scale_extra_token = std::move(han_scale_extra_token);
}

InferenceBackend::~InferenceBackend() = default;

bool InferenceBackend::load(const TextModelSpec& requested, std::string* error,
                            TextPrefillPolicy prefill_policy,
                            TextSchedulerPolicy scheduler_policy,
                            std::size_t* pending_device_bytes) {
#if defined(ENGINE_ENABLE_HIP)
  return load(LoadTextModel, requested, error, prefill_policy, scheduler_policy,
              pending_device_bytes);
#else
  SetError(error, "HTTP inference requires the HIP backend");
  return false;
#endif
}
#if defined(ENGINE_ENABLE_HIP)
bool InferenceBackend::load(const TextModelBuilder& build,
                            const TextModelSpec& spec, std::string* error,
                            TextPrefillPolicy prefill_policy,
                            TextSchedulerPolicy scheduler_policy,
                            std::size_t* pending_device_bytes) {
  try {
    const std::lock_guard update(impl_->update_mutex);
    auto state = std::make_shared<Impl::State>();
    if (!build(spec, *state, error))
      return false;
    for (const auto& choice : spec.default_lora)
      if (!state->loras ||
          state->loras->Find(choice.name) == state->loras->adapters().size()) {
        SetError(error, "--default-lora " + choice.name +
                            " is not an adapter loaded by --lora");
        return false;
      }
    state->default_lora = spec.default_lora;
    auto runner = std::move(state->runner);
    state->max_context = runner->Descriptor().max_context;
    state->model_id = runner->Descriptor().model_id;
    state->sampling_defaults.model = state->preset;
    state->sampling_defaults.supplied = {};
    if (state->supports_logit_bias) {
      state->han_tokens =
          PrepareHanTokens(*runner, impl_->han_scale_extra_token);
      state->logit_bias = std::make_shared<const sampling::LogitBiasCatalog>(
          runner->VocabularySize(), std::vector<sampling::LogitBiasProfile>{});
    }
    std::optional<TextRunnerDiskCacheOptions> disk;
    if (DiskCacheEnabled(spec.disk_cache_config))
      disk = TextRunnerDiskCacheOptions{
          .directory = spec.disk_cache_config.directory,
          .capacity_bytes = spec.disk_cache_config.capacity_bytes};
    Logger::Info("loader",
                 "event=load_phase phase=sessions " + Logger::MemoryStatus());
    auto pending = pending_device_bytes ? *pending_device_bytes : 0;
    auto pool = std::make_shared<TextRunnerPool>(
        std::move(runner), spec.session_count, std::move(disk),
        pending_device_bytes ? &pending : nullptr);
    state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(pool), prefill_policy, scheduler_policy,
        generation_counters());
    state->chat =
        state->scheduler->runner().DescribeChat(state->reasoning_defaults);
    const std::lock_guard lock(impl_->state_mutex);
    impl_->state = std::move(state);
    if (pending_device_bytes)
      *pending_device_bytes = pending;
    return true;
  } catch (const std::exception& e) {
    SetError(error, e.what());
    return false;
  }
}
#endif
std::string InferenceBackend::model_id() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_id : "unknown";
#else
  return "unknown";
#endif
}

std::vector<std::string> InferenceBackend::model_ids() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr)
    return {"unknown"};
  std::vector<std::string> ids{state->model_id};
  ids.insert(ids.end(), state->extra_model_ids.begin(),
             state->extra_model_ids.end());
  return ids;
#else
  return {"unknown"};
#endif
}

bool InferenceBackend::ready() const {
#if defined(ENGINE_ENABLE_HIP)
  return impl_->Snapshot() != nullptr;
#else
  return false;
#endif
}

bool InferenceBackend::device_lost() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler->device_lost();
#else
  return false;
#endif
}

std::vector<adapt::LoraChoice> InferenceBackend::default_lora() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state ? state->default_lora : std::vector<adapt::LoraChoice>{};
#else
  return {};
#endif
}

std::vector<std::string> InferenceBackend::lora_adapters() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  std::vector<std::string> names;
  if (state && state->loras)
    for (const auto& adapter : state->loras->adapters())
      names.push_back(adapter.name);
  return names;
#else
  return {};
#endif
}

std::vector<AbliterationInfo> InferenceBackend::abliteration_profiles() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state ? state->abliteration : std::vector<AbliterationInfo>{};
#else
  return {};
#endif
}

bool InferenceBackend::supports_images() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->supports_images;
#else
  return false;
#endif
}

bool InferenceBackend::supports_videos() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->supports_videos;
#else
  return false;
#endif
}

bool InferenceBackend::replays_turn_blocks() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler != nullptr &&
         state->scheduler->runner().ReplaysTurnBlocks();
#else
  return false;
#endif
}

ChatCapabilities InferenceBackend::chat_capabilities() const {
#if defined(ENGINE_ENABLE_HIP)
  if (const auto state = impl_->Snapshot())
    return state->chat;
#endif
  return {};
}

std::string InferenceBackend::hc_mode() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->hc_mode : std::string{};
#else
  return {};
#endif
}

bool InferenceBackend::supports_han_scale() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->han_tokens != nullptr;
#else
  return false;
#endif
}

bool InferenceBackend::supports_typical_acceptance() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->supports_typical_acceptance;
#else
  return false;
#endif
}

std::shared_ptr<const sampling::LogitBiasCatalog>
InferenceBackend::logit_bias_catalog() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->logit_bias : nullptr;
#else
  return nullptr;
#endif
}

bool InferenceBackend::load_logit_bias_profiles(
    const std::filesystem::path& directory, std::string* error) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr || impl_->state->logit_bias == nullptr) {
    SetError(error, "--logit-bias-profiles is unavailable on this model");
    return false;
  }
  const auto started = Clock::now();
  const auto& runner = impl_->state->scheduler->runner();
  std::vector<sampling::LogitBiasProfile> profiles;
  try {
    profiles = sampling::LoadLogitBiasProfiles(
        directory, runner.VocabularySize(), [&](sampling::TokenId token) {
          const TextRunnerToken id = token;
          return runner.Decode(std::span(&id, 1));
        });
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
  using Milliseconds = std::chrono::duration<double, std::milli>;
  for (const auto& profile : profiles)
    Logger::Info(
        "loader",
        "event=logit_bias_profile name=" + profile.name + " scope=" +
            std::string(sampling::LogitBiasScopeName(profile.scope)) +
            " bias=" + std::to_string(profile.bias) +
            " tokens=" + std::to_string(profile.tokens.size()) +
            " string_tokens=" + std::to_string(profile.string_matches));
  Logger::Info("loader", "event=logit_bias_profiles_loaded profiles=" +
                             std::to_string(profiles.size()) + " prepare_ms=" +
                             std::to_string(
                                 Milliseconds(Clock::now() - started).count()));
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->logit_bias = std::make_shared<const sampling::LogitBiasCatalog>(
      runner.VocabularySize(), std::move(profiles));
  impl_->state = std::move(updated);
  return true;
#else
  (void)directory;
  SetError(error, "--logit-bias-profiles is unavailable on this model");
  return false;
#endif
}

#if defined(ENGINE_ENABLE_HIP)
namespace {
/// `profiles` with `profile` in file name order (the name followed by
/// `.json`), replacing the one of its name.
std::vector<sampling::LogitBiasProfile> WithLogitBiasProfile(
    std::span<const sampling::LogitBiasProfile> profiles,
    sampling::LogitBiasProfile profile) {
  std::vector<sampling::LogitBiasProfile> result;
  for (const auto& loaded : profiles)
    if (loaded.name != profile.name)
      result.push_back(loaded);
  if (result.size() >= sampling::kMaxLogitBiasProfiles)
    throw ProfileUpdateError(
        400, "invalid_logit_bias_profile",
        "more than " + std::to_string(sampling::kMaxLogitBiasProfiles) +
            " logit-bias profiles");
  const auto file = [](const sampling::LogitBiasProfile& p) {
    return p.name + ".json";
  };
  const auto at = std::ranges::upper_bound(result, file(profile), {}, file);
  result.insert(at, std::move(profile));
  return result;
}
}  // namespace
#endif

AbliterationInfo InferenceBackend::put_abliteration_profile(
    std::string_view name, std::string_view body) {
#if defined(ENGINE_ENABLE_HIP)
  return UpdateProfile(name, body);
#else
  return TextGenerationBackend::put_abliteration_profile(name, body);
#endif
}
AbliterationInfo InferenceBackend::delete_abliteration_profile(
    std::string_view name) {
#if defined(ENGINE_ENABLE_HIP)
  return UpdateProfile(name, std::nullopt);
#else
  return TextGenerationBackend::delete_abliteration_profile(name);
#endif
}
#if defined(ENGINE_ENABLE_HIP)
AbliterationInfo InferenceBackend::UpdateProfile(
    std::string_view name, std::optional<std::string_view> body) {
  const std::lock_guard update(impl_->update_mutex);
  const auto state = impl_->Snapshot();
  if (!state || !state->update_profiles)
    throw ProfileUpdateError(
        400, "unsupported_profile_update",
        "runtime abliteration profile updates are unavailable on this model");
  auto profiles = state->update_profiles(name, body, [&](auto work) {
    state->scheduler->RunBetweenSteps(std::move(work));
  });
  const auto& source = body ? profiles : state->abliteration;
  const auto found = std::ranges::find(source, name, &AbliterationInfo::name);
  if (found == source.end())
    throw ProfileUpdateError(500, "internal_error", "missing profile summary");
  auto result = *found;
  const std::lock_guard lock(impl_->state_mutex);
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->abliteration = std::move(profiles);
  Logger::Info("server", "event=abliteration_profile_update action=" +
                             std::string(body ? "put" : "delete") +
                             " name=" + std::string(name) + " profiles=" +
                             std::to_string(updated->abliteration.size()));
  impl_->state = std::move(updated);
  return result;
}
#endif
sampling::LogitBiasProfile InferenceBackend::put_logit_bias_profile(
    std::string_view name, std::string_view body) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> update(impl_->update_mutex);
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->logit_bias == nullptr)
    throw ProfileUpdateError(
        400, "unsupported_profile_update",
        "logit-bias profiles are unavailable on this model");
  if (body.size() > kMaxLogitBiasProfileBytes)
    throw ProfileUpdateError(413, "payload_too_large",
                             "a logit-bias profile is at most 1 MiB");
  const auto& runner = state->scheduler->runner();
  sampling::LogitBiasProfile profile;
  try {
    profile = sampling::ParseLogitBiasProfile(body, "request body");
    if (profile.name != name)
      throw std::invalid_argument("logit bias: the body names profile '" +
                                  profile.name + "', the path '" +
                                  std::string(name) + "'");
    sampling::ResolveLogitBiasProfiles(
        std::span(&profile, 1), runner.VocabularySize(),
        [&](sampling::TokenId token) {
          const TextRunnerToken id = token;
          return runner.Decode(std::span(&id, 1));
        });
  } catch (const std::invalid_argument& e) {
    throw ProfileUpdateError(400, "invalid_logit_bias_profile", e.what());
  }
  auto profiles = WithLogitBiasProfile(state->logit_bias->profiles(), profile);
  ReplaceLogitBiasProfiles(std::move(profiles), "put", name);
  return profile;
#else
  return TextGenerationBackend::put_logit_bias_profile(name, body);
#endif
}

sampling::LogitBiasProfile InferenceBackend::delete_logit_bias_profile(
    std::string_view name) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> update(impl_->update_mutex);
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->logit_bias == nullptr)
    throw ProfileUpdateError(
        400, "unsupported_profile_update",
        "logit-bias profiles are unavailable on this model");
  const auto* removed = state->logit_bias->Find(name);
  if (removed == nullptr)
    throw ProfileUpdateError(
        404, "unknown_logit_bias_profile",
        "no logit-bias profile is named '" + std::string(name) + "'");
  auto result = *removed;
  std::vector<sampling::LogitBiasProfile> profiles;
  for (const auto& profile : state->logit_bias->profiles())
    if (profile.name != name)
      profiles.push_back(profile);
  ReplaceLogitBiasProfiles(std::move(profiles), "delete", name);
  return result;
#else
  return TextGenerationBackend::delete_logit_bias_profile(name);
#endif
}

#if defined(ENGINE_ENABLE_HIP)
void InferenceBackend::ReplaceLogitBiasProfiles(
    std::vector<sampling::LogitBiasProfile> profiles, std::string_view action,
    std::string_view name) {
  const auto count = profiles.size();
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  // A new catalog with an empty combination cache: requests already
  // admitted keep the offsets they resolved, later ones never see an array
  // built from the replaced profile.
  updated->logit_bias = std::make_shared<const sampling::LogitBiasCatalog>(
      updated->logit_bias->vocabulary_size(), std::move(profiles));
  impl_->state = std::move(updated);
  Logger::Info("server",
               "event=logit_bias_profile_update action=" + std::string(action) +
                   " name=" + std::string(name) +
                   " profiles=" + std::to_string(count));
}
#endif

std::shared_ptr<CollectionRunner> InferenceBackend::collection_runner() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state && state->collection)
    return state->collection(
        [scheduler = state->scheduler](auto work) {
          return scheduler->RunWhenIdle(std::move(work));
        },
        [scheduler = state->scheduler](auto work) {
          scheduler->RunBetweenSteps(std::move(work));
        });
#endif
  return nullptr;
}
bool InferenceBackend::supports_continue_final_message() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr &&
         state->scheduler->runner().SupportsContinueFinalMessage();
#else
  return false;
#endif
}
std::optional<tokenization::ToolFormat> InferenceBackend::model_tool_format()
    const {
#if defined(ENGINE_ENABLE_HIP)
  if (const auto state = impl_->Snapshot())
    return state->scheduler->runner().ToolFormat();
#endif
  return std::nullopt;
}

bool InferenceBackend::supports_scoring() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler->runner().SupportsScoring();
#else
  return false;
#endif
}

std::uint32_t InferenceBackend::max_context() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->max_context : 0;
#else
  return 0;
#endif
}

std::vector<InferenceBackend::SessionState> InferenceBackend::session_states()
    const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->scheduler->SessionStates()
                          : std::vector<SessionState>{};
#else
  return {};
#endif
}

InferenceBackend::SamplingDefaults InferenceBackend::sampling_defaults() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->sampling_defaults : SamplingDefaults{};
#else
  return {};
#endif
}

ReasoningOptions InferenceBackend::reasoning_defaults() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->reasoning_defaults : ReasoningOptions{};
#else
  return {};
#endif
}

InferenceBackend::InitialOutputState InferenceBackend::initial_output_state(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr
             ? state->scheduler->runner().InitialOutputState(request)
             : InitialOutputState::kAuto;
#else
  (void)request;
  return InitialOutputState::kAuto;
#endif
}

std::string InferenceBackend::model_path() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_path : std::string{};
#else
  return {};
#endif
}

std::string InferenceBackend::build_info() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->build_info : std::string{};
#else
  return {};
#endif
}

void InferenceBackend::set_served_artifact(const std::string& model_path,
                                           const std::string& build_info) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_path = model_path;
  updated->build_info = build_info;
  impl_->state = std::move(updated);
#else
  (void)model_path;
  (void)build_info;
#endif
}

void InferenceBackend::set_model_ids(std::vector<std::string> model_ids) {
#if defined(ENGINE_ENABLE_HIP)
  if (model_ids.empty()) {
    return;
  }
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_id = std::move(model_ids.front());
  updated->extra_model_ids.assign(
      std::make_move_iterator(model_ids.begin() + 1),
      std::make_move_iterator(model_ids.end()));
  impl_->state = std::move(updated);
#else
  (void)model_ids;
#endif
}

void InferenceBackend::set_sampling_defaults(
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    sampling::SamplingOverrides supplied) {
#if defined(ENGINE_ENABLE_HIP)
  sampling_config.Validate();
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->sampling_defaults.max_tokens = max_tokens;
  updated->sampling_defaults.sampling = sampling_config;
  updated->sampling_defaults.supplied = supplied;
  impl_->state = std::move(updated);
#else
  (void)max_tokens;
  (void)sampling_config;
  (void)supplied;
#endif
}

void InferenceBackend::set_reasoning_defaults(
    const ReasoningOptions& reasoning) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->reasoning_defaults = reasoning;
  updated->chat = updated->scheduler->runner().DescribeChat(reasoning);
  impl_->state = std::move(updated);
#else
  (void)reasoning;
#endif
}

InferenceBackend::Result InferenceBackend::complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool cache_prompt, bool cache_persist) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  auto prompt_tokens = state->scheduler->runner().Tokenize(prompt);
  return impl_->GenerateScheduled(
      state, std::move(prompt_tokens), request_start, max_tokens,
      sampling_config, is_cancelled, on_token, std::string(client_id), {},
      cache_prompt, 0, stop_sequences, InitialOutputState::kContent,
      /*system_prefix_tokens=*/0, cache_persist);
#else
  (void)cache_prompt;
  (void)cache_persist;
  (void)client_id;
  (void)stop_sequences;
  (void)prompt;
  (void)max_tokens;
  (void)sampling_config;
  (void)is_cancelled;
  (void)on_token;
  return {};
#endif
}

InferenceBackend::Result InferenceBackend::chat(
    const ChatRequest& request, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  if (request.score_assistant)
    return impl_
        ->StartScoring(state, request, request_start, is_cancelled, false)
        ->Wait(on_token, {}, {});
  auto effective_sampling = sampling_config;
  auto constrained = ConstrainChatRequest(request, state->scheduler->runner(),
                                          &effective_sampling);
  if (request.abliteration && state->abliteration.empty())
    throw std::invalid_argument(
        "abliteration profile is not available on this backend");
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt =
      state->scheduler->runner().PreparePrompt(effective_request, is_cancelled);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    return {};
  }
  effective_sampling.generated_prefix = prompt->generated_prefix;
  const auto initial =
      state->scheduler->runner().InitialOutputState(effective_request);
  // Only a backend that applies typical acceptance tracks reasoning for it.
  effective_sampling.typical_acceptance =
      effective_sampling.typical_acceptance &&
      state->supports_typical_acceptance;
  // A reply in reasoning, or one that may open it (BuildReasoningBudget).
  effective_sampling.reasoning_budget =
      RequestReasoning(request, effective_sampling, state->han_tokens,
                       state->scheduler->runner(), prompt->tokens, initial);
  // A request that reuses nothing still writes the system-prompt checkpoint
  // when it persists (TextRunnerPool::Acquire), as a cold reusing one does.
  const std::size_t system_prefix_tokens =
      request.cache_prompt || request.cache_persist
          ? prompt->system_prefix_tokens
          : 0;
  return impl_->GenerateScheduled(
      state, std::move(prompt->tokens), request_start, max_tokens,
      effective_sampling, is_cancelled, on_token, request.client_id,
      std::move(prompt->context), request.cache_prompt,
      prompt->cache_prefix_tokens, request.stop_sequences, initial,
      system_prefix_tokens, request.cache_persist,
      StopSequenceSuffix(request.ContinuationText(), request.stop_sequences),
      /*chat_template=*/true,
      /*align_live_frontier=*/!request.continue_final_message);
#else
  (void)request;
  (void)max_tokens;
  (void)sampling_config;
  (void)is_cancelled;
  (void)on_token;
  return {};
#endif
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, bool stream_output, bool ignore_eos,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool return_progress, bool cache_prompt, bool cache_persist) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return TextGenerationBackend::start_complete(
        prompt, max_tokens, sampling_config, is_cancelled, stream_output,
        ignore_eos, client_id, stop_sequences, return_progress, cache_prompt,
        cache_persist);
  }
  auto prompt_tokens = state->scheduler->runner().Tokenize(prompt);
  auto scheduled_request = state->scheduler->Submit(
      std::move(prompt_tokens), max_tokens, state->Applied(sampling_config),
      is_cancelled, stream_output,
      TextRequestMetadata{
          .client_id = client_id.empty() ? "anonymous" : std::string(client_id),
          .deadline = std::nullopt,
          .request_start = request_start,
          .prompt_context = {},
          .cache_prompt = cache_prompt,
          .cache_persist = cache_persist,
          .cache_prefix_tokens = 0,
          .stop_at_eos = !ignore_eos,
          .stop_sequences = stop_sequences,
          .return_progress = return_progress,
      });
  return std::make_shared<Impl::ScheduledGenerationRequest>(
      state, std::move(scheduled_request));
#else
  return TextGenerationBackend::start_complete(
      prompt, max_tokens, sampling_config, is_cancelled, stream_output,
      ignore_eos, client_id, stop_sequences, return_progress, cache_prompt,
      cache_persist);
#endif
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_chat(const ChatRequest& request, std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling_config,
                             const CancellationCheck& is_cancelled,
                             bool stream_output) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return TextGenerationBackend::start_chat(
        request, max_tokens, sampling_config, is_cancelled, stream_output);
  }

  if (request.score_assistant)
    return impl_->StartScoring(state, request, request_start, is_cancelled,
                               stream_output);

  auto effective_sampling = sampling_config;
  std::optional<tokenization::ToolFormat> tool_format;
  auto constrained = ConstrainChatRequest(request, state->scheduler->runner(),
                                          &effective_sampling, &tool_format);
  if (request.abliteration && state->abliteration.empty())
    throw std::invalid_argument(
        "abliteration profile is not available on this backend");
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt =
      state->scheduler->runner().PreparePrompt(effective_request, is_cancelled);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    return TextGenerationBackend::start_chat(
        request, max_tokens, sampling_config, is_cancelled, stream_output);
  }

  effective_sampling.generated_prefix = prompt->generated_prefix;
  const auto initial =
      state->scheduler->runner().InitialOutputState(effective_request);
  // Only a backend that applies typical acceptance tracks reasoning for it.
  effective_sampling.typical_acceptance =
      effective_sampling.typical_acceptance &&
      state->supports_typical_acceptance;
  // A reply in reasoning, or one that may open it (BuildReasoningBudget).
  effective_sampling.reasoning_budget =
      RequestReasoning(request, effective_sampling, state->han_tokens,
                       state->scheduler->runner(), prompt->tokens, initial);
  const std::string client_id =
      request.client_id.empty() ? "anonymous" : request.client_id;
  // Before Submit moves the tokens: argument evaluation order is unspecified.
  // A request that reuses nothing still writes the system-prompt checkpoint
  // when it persists (TextRunnerPool::Acquire), as a cold reusing one does.
  const std::size_t system_prefix_tokens =
      request.cache_prompt || request.cache_persist
          ? prompt->system_prefix_tokens
          : 0;
  auto scheduled_request = state->scheduler->Submit(
      std::move(prompt->tokens), max_tokens, state->Applied(effective_sampling),
      is_cancelled, stream_output,
      TextRequestMetadata{
          .client_id = client_id,
          .deadline = std::nullopt,
          .request_start = request_start,
          .prompt_context = std::move(prompt->context),
          .cache_prompt = request.cache_prompt,
          .cache_persist = request.cache_persist,
          .cache_prefix_tokens = prompt->cache_prefix_tokens,
          .system_prefix_tokens = system_prefix_tokens,
          .stop_sequences = request.stop_sequences,
          .stop_prefix = StopSequenceSuffix(request.ContinuationText(),
                                            request.stop_sequences),
          .return_progress = request.return_progress,
          .chat_template = true,
          .align_live_frontier = !request.continue_final_message,
          .initial_phase = initial,
      });
  return std::make_shared<Impl::ScheduledGenerationRequest>(
      state, std::move(scheduled_request), initial, tool_format);
#else
  return TextGenerationBackend::start_chat(request, max_tokens, sampling_config,
                                           is_cancelled, stream_output);
#endif
}

InferenceBackend::Result InferenceBackend::chat(
    const std::vector<tokenization::ChatMessage>& messages,
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled) {
  return chat(ChatRequest{messages}, max_tokens, sampling_config, is_cancelled);
}

std::size_t InferenceBackend::count_tokens(std::string_view text) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return 0;
  }
  return state->scheduler->runner().Tokenize(text).size();
#else
  (void)text;
  return 0;
#endif
}

std::optional<std::size_t> InferenceBackend::count_chat_tokens(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  // The same preparation as chat(): constrained tool or format requests add
  // prompt text before the template is rendered.
  auto sampling = sampling::SamplingConfig{};
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(), &sampling);
  if (request.abliteration && state->abliteration.empty())
    throw std::invalid_argument(
        "abliteration profile is not available on this backend");
  const auto& effective_request = constrained ? *constrained : request;
  return state->scheduler->runner().CountPromptTokens(effective_request);
#else
  (void)request;
  return std::nullopt;
#endif
}

std::optional<std::string> InferenceBackend::render_chat_prompt(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  // The same preparation as count_chat_tokens(), so the text is what chat()
  // would tokenize.
  auto sampling = sampling::SamplingConfig{};
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(), &sampling);
  if (request.abliteration && state->abliteration.empty())
    throw std::invalid_argument(
        "abliteration profile is not available on this backend");
  const auto& effective_request = constrained ? *constrained : request;
  return state->scheduler->runner().RenderPrompt(effective_request);
#else
  (void)request;
  return std::nullopt;
#endif
}

std::optional<std::vector<std::uint32_t>> InferenceBackend::tokenize(
    std::string_view text) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  return state->scheduler->runner().Tokenize(text);
#else
  (void)text;
  return std::nullopt;
#endif
}

}  // namespace gufo::server
