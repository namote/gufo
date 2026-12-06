#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <sstream>
#include <utility>

#include "src/cache/persistence_identity.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/device_code_identity.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/text/hip_text_runner.hpp"
#include "src/core/text/model_artifact.hpp"
#include "src/core/text/model_load.hpp"
#include "src/core/text/request_memory_budget.hpp"
#include "src/families/qwen/draft_artifact.hpp"
#include "src/families/qwen/native_pack.hpp"
#include "src/families/qwen/runner_prompt.hpp"
#include "src/families/qwen/score_assistant.hpp"
#include "src/models/qwen4exp/activation_collection.hpp"
#include "src/models/qwen4exp/continuation_adapter.hpp"
#include "src/models/qwen4exp/engine.hpp"
#include "src/models/qwen4exp/text_runner.hpp"

namespace gufo::server {

namespace {
// Each Flash-Next request owns its recurrent/KV state and snapshots. Target
// projections share batches; sampling and rollback remain request-local.
constexpr std::string_view kQwenFlashNextStateAbi =
    "qwen38-flash-next-rocm-session-v1";

using QwenFlashNextModel = models::qwen4exp::Model;
using QwenFlashNextSession = models::qwen4exp::Session;

std::vector<std::int32_t> QwenFlashNextEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

class QwenFlashNextTextRunnerState final : public TextRunnerState {
public:
  QwenFlashNextTextRunnerState(QwenFlashNextSession& session,
                               cache::Adapter& adapter, cache::Slot& slot)
      : session_(&session), adapter_(&adapter), slot_(&slot) {}
  /// A state owning its session, for runners without a component cache
  /// (KVarN K/V): the session pool's slots, invalidated by a session reset.
  explicit QwenFlashNextTextRunnerState(
      std::unique_ptr<QwenFlashNextSession> session)
      : owned_(std::move(session)), session_(owned_.get()) {}

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    if (adapter_ != nullptr)
      (void)adapter_->Invalidate(*slot_);
    else
      session_->ResetForReuse();
    position_ = 0;
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    session_->SetCancellationCheck(check);
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] QwenFlashNextSession& session() const { return *session_; }
  [[nodiscard]] models::qwen4exp::ContinuationAdapter& adapter() const {
    if (adapter_ == nullptr)
      throw std::logic_error("Flash-Next state has no continuation adapter");
    return dynamic_cast<models::qwen4exp::ContinuationAdapter&>(*adapter_);
  }
  [[nodiscard]] cache::Slot& slot() const { return *slot_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<QwenFlashNextSession> owned_;
  QwenFlashNextSession* session_{};
  cache::Adapter* adapter_{};
  cache::Slot* slot_{};
  std::size_t position_{0};
};

QwenFlashNextTextRunnerState& RequireQwenFlashNextState(
    TextRunnerState& state) {
  auto* qfn = dynamic_cast<QwenFlashNextTextRunnerState*>(&state);
  if (qfn == nullptr) {
    throw std::logic_error("text runner state is not Qwen3.8-Flash-Next");
  }
  return *qfn;
}

const QwenFlashNextTextRunnerState& RequireQwenFlashNextState(
    const TextRunnerState& state) {
  const auto* qfn = dynamic_cast<const QwenFlashNextTextRunnerState*>(&state);
  if (qfn == nullptr) {
    throw std::logic_error("text runner state is not Qwen3.8-Flash-Next");
  }
  return *qfn;
}

class QwenFlashNextTextRunner final : public QwenChatRunner {
public:
  QwenFlashNextTextRunner(std::shared_ptr<QwenFlashNextModel> model,
                          std::uint32_t max_context, bool use_mtp,
                          std::uint32_t max_draft_tokens,
                          std::string artifact_fingerprint = {},
                          std::string draft_fingerprint = {},
                          std::size_t kv_pool_bytes = 0)
      : QwenChatRunner(
            model->tokenizer(), model->VisionEncoder(), max_context,
            models::qwen4exp::Traits(model->config().profile).chat_family),
        model_(std::move(model)),
        use_mtp_(use_mtp),
        max_draft_tokens_(max_draft_tokens) {
    if (kv_pool_bytes) {
      const auto geometry =
          model_->KvGeometry(use_mtp_ ? core::SessionMode::kSpeculative
                                      : core::SessionMode::kAutoregressive,
                             max_context_);
      const auto blocks = kv_pool_bytes / geometry.bytes_per_block();
      if (blocks < geometry.blocks() ||
          blocks > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument(
            "Flash-Next KV pool must hold at least one full context");
      kv_pool_ = std::make_shared<hip::KvBlockPool>(
          std::vector<hip::KvBlockPlane>(geometry.planes().begin(),
                                         geometry.planes().end()),
          static_cast<std::uint32_t>(blocks));
      Logger::Info(
          "cache",
          "event=kv_pool_created model=flash-next blocks=" +
              std::to_string(blocks) +
              " block_bytes=" + std::to_string(geometry.bytes_per_block()) +
              " bytes=" + std::to_string(kv_pool_->geometry().bytes()));
    }
    // The typed in-process API owns an immutable loaded model but need not
    // supply file fingerprints when disk caching is disabled. Its model
    // lifetime is an exact process-local identity; durable caches still
    // require the validated full artifact fingerprints below.
    if (!artifact_fingerprint.empty()) {
      const auto& traits = models::qwen4exp::Traits(model_->config().profile);
      const auto payload = models::qwen4exp::Session::SnapshotPayloadVersion(
          model_->RecurrentState(), model_->Kvarn());
      std::optional<DraftIdentity> draft;
      if (use_mtp_) {
        DraftIdentity provider{.fingerprint = draft_fingerprint,
                               .max_tokens = max_draft_tokens_};
        if (model_->HasMtp())
          provider.backend = "qfn-mtp-v1";
        else if (model_->HasDFlash())
          provider.backend = "dflash2-gfx1151-v1";
        draft = provider;
      }
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = TextCompatibilityIdentity(
              {.model_kind = traits.name,
               .artifact_scheme = model_->IsNativeExl3()
                                      ? core::kNativeIdentityScheme
                                      : core::kGgufIdentityScheme,
               .artifact_fingerprint = artifact_fingerprint,
               .template_id = tokenization::QwenChatTemplate::TemplateIdOf(
                   traits.chat_family),
               .template_sha256 =
                   tokenization::QwenChatTemplate::ReferenceSha256Of(
                       traits.chat_family),
               .state_abi_version =
                   models::qwen4exp::kContinuationStateAbiVersion,
               .payload_layout = "qfn-rocm-session-snapshot",
               .payload_version = payload,
               .position_policy = models::qwen4exp::RopePositionPolicy(
                   model_->config().rope_scaling),
               .hc_mode = models::qwen4exp::HcModeName(model_->hc_mode()),
               .recurrent_state = models::qwen4exp::rocm::GdnStateFormatName(
                   model_->RecurrentState())},
              draft),
          .payload_version = payload,
      };
      component_identity_ = persistence_->compatibility_identity;
    } else {
      std::ostringstream identity;
      identity << "schema=gufo-process-text-continuation-v1\n"
               << "model_instance=" << model_.get() << '\n'
               << "mtp=" << use_mtp_ << '\n'
               << "draft_max_tokens=" << max_draft_tokens_ << '\n'
               << "hc_mode=" << models::qwen4exp::HcModeName(model_->hc_mode())
               << '\n';
      if (model_->RecurrentState() ==
          models::qwen4exp::rocm::GdnStateFormat::kFp16)
        identity << "recurrent_state=fp16\n";
      const auto canonical = identity.str();
      component_identity_.assign(canonical.begin(), canonical.end());
    }
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger&) const override {
    return CreateHipComponentCacheResources(
        std::make_unique<models::qwen4exp::ContinuationAdapter>(
            model_,
            use_mtp_ ? core::SessionMode::kSpeculative
                     : core::SessionMode::kAutoregressive,
            max_context_, component_identity_, kv_pool_),
        [budget = image_memory_, deferred = model_->DeferredScratchBytes()] {
          return budget->ReservedBytes() + deferred;
        });
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& flash = dynamic_cast<models::qwen4exp::ContinuationAdapter&>(adapter);
    return std::make_unique<QwenFlashNextTextRunnerState>(
        flash.GetSession(slot), adapter, slot);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    RequireQwenFlashNextState(state).set_position(position);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi =
            std::string(kQwenFlashNextStateAbi) +
            (model_->Kvarn() ? "+" + std::string(model_->KvCacheName()) : "") +
            (model_->RecurrentState() ==
                     models::qwen4exp::rocm::GdnStateFormat::kFp16
                 ? "+fp16-recurrent"
                 : ""),
        .max_context = max_context_,
        .kv_cache_type = std::string(model_->KvCacheName()),
        .kv_layout_version = 4,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_mtp_,
                .batched_multi_token_decode = use_mtp_,
                .batched_multi_token_decode_max_width = use_mtp_ ? 8u : 0u,
                .prefix_reuse = true,
                .in_pass_checkpoint = !model_->Kvarn() && !kv_pool_,
                .partial_prefill_retention = true,
                // Sparse prefill tiles group four queries from each pass
                // start: one selection block (compress ratio).
                .prefill_alignment =
                    std::max<std::size_t>(1, model_->config().compress_ratio),
                // A lone prompt step (nothing else prefilling, capturing or
                // decoding) may take one wide pass while a session is free.
                .lone_prefill_tokens = model_->WidePassStatus().rows,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] RowBlockPool RowBlocks() const override {
    if (!kv_pool_)
      return {};
    return {.total_blocks = kv_pool_->blocks(),
            .free_blocks = kv_pool_->free_blocks(),
            .block_rows = hip::kKvBlockTokens,
            .row_guard_rows = model_->config().compress_ratio,
            .checkpoint_blocks_retained = true,
            .progressive_row_admission = true};
  }
  void ReserveRowBlocks(TextRunnerState& state,
                        std::size_t rows) const override {
    auto& flash = RequireQwenFlashNextState(state);
    flash.adapter().ReserveKvRows(
        flash.slot(), static_cast<std::uint32_t>(rows), kRowBlockMargin);
  }
  void ReleaseRowBlocks(TextRunnerState& state) const noexcept override {
    auto& flash = RequireQwenFlashNextState(state);
    flash.adapter().ReleaseKvReservation(flash.slot());
  }

  std::string MemoryReport(const TextRunnerState& state) const override {
    const auto& flash =
        dynamic_cast<const QwenFlashNextTextRunnerState&>(state);
    const auto memory = flash.session().Memory();
    std::size_t free = 0, total = 0;
    const bool heap = hipMemGetInfo(&free, &total) == hipSuccess;
    std::ostringstream out;
    out << "session_device_total_bytes=" << memory.device_bytes
        << " session_rollback_bytes=" << memory.rollback_bytes
        << " session_vision_bytes=" << memory.vision_bytes
        << " session_graph_count=" << memory.graph_count
        << " session_host_vector_bytes=" << memory.host_vector_bytes
        << " model_resident_bytes=" << model_->ResidentBytes()
        << " deferred_scratch_budget_bytes=" << model_->DeferredScratchBytes()
        << " pending_image_and_cache_budget_bytes="
        << image_memory_->ReservedBytes() << " graph_bytes=unmeasured";
    if (heap)
      out << " device_free_bytes=" << free;
    if (kv_pool_) {
      const auto reserved = kv_pool_->reserved_blocks();
      const auto available = kv_pool_->free_blocks();
      out << " kv_pool_bytes=" << kv_pool_->geometry().bytes()
          << " kv_total_blocks=" << kv_pool_->blocks()
          << " kv_free_blocks=" << available
          << " kv_reserved_blocks=" << reserved
          << " kv_used_blocks=" << kv_pool_->blocks() - available - reserved;
    }
    return out.str();
  }

  RequestMemoryClaim ImageClaim(const TextPromptContext* context) const {
    const auto* image = dynamic_cast<const QwenImageContext*>(context);
    if (!image || !image->prompt || image->prompt->images.empty())
      return {};
    RequestMemoryClaim claim;
    claim.persistent_bytes =
        std::size_t{image->prompt->rope.PrefixLength()} * 12 + 64;
    for (const auto& input : image->prompt->images) {
      const auto memory = models::qwen::vision::EstimateImageMemory(
          input.pixels->width, input.pixels->height,
          model_->config().hidden_size,
          model_->VisionEncoder() && model_->VisionEncoder()->IsExl3());
      if (memory.embedding_bytes >
          std::numeric_limits<std::size_t>::max() - claim.persistent_bytes)
        throw std::length_error("image request memory size overflows");
      claim.persistent_bytes += memory.embedding_bytes;
      claim.scratch_bytes = std::max(claim.scratch_bytes, memory.scratch_bytes);
    }
    return claim;
  }
  static MemoryHeadroom ImageHeadroomFor(std::size_t deferred) {
    std::size_t free = 0, total = 0;
    if (hipMemGetInfo(&free, &total) != hipSuccess)
      throw std::runtime_error("cannot query image memory headroom");
    // Host: RAM left to the OS. Device: hip::kDispatchReserve, the device
    // heap kept free for driver command submission (heap_placement.hpp).
    return ComputeMemoryHeadroom(HostAvailableBytes(),
                                 kHostSnapshotHeadroomBytes, free,
                                 gufo::hip::kDispatchReserve, deferred);
  }
  RequestMemoryClaim RequestMemoryClaimFor(
      const TextPromptContext* context) const override {
    return ImageClaim(context);
  }
  MemoryCheck CheckRequestMemory(RequestMemoryClaim claim,
                                 bool releasable_elsewhere) const override {
    return image_memory_->Check(
        claim,
        [this] { return ImageHeadroomFor(model_->DeferredScratchBytes()); },
        releasable_elsewhere);
  }
  std::shared_ptr<void> ReserveRequestMemory(
      const TextPromptContext* context) const override {
    return image_memory_->Acquire(ImageClaim(context), [this] {
      return ImageHeadroomFor(model_->DeferredScratchBytes());
    });
  }

  std::size_t ReleaseOptionalDeviceMemory() override {
    // Drafts then read the EXL3 head prefix in place.
    const auto freed = model_->ReleaseDraftHeadCopy();
    if (freed)
      Logger::Info("loader", "event=draft_head_copy_released bytes=" +
                                 std::to_string(freed));
    return freed;
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      const auto deferred = model_->DeferredScratchBytes();
      capacity = free_bytes > deferred ? free_bytes - deferred : 0;
    }
    // Admission charges complete snapshot payloads. Flash-Next can retain
    // mutable state and protected K/V rows in private device storage.
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes =
            model_->BaseSessionBytes(
                use_mtp_ ? gufo::core::SessionMode::kSpeculative
                         : gufo::core::SessionMode::kAutoregressive,
                max_context_) -
            (kv_pool_ ? model_
                            ->KvGeometry(
                                use_mtp_ ? core::SessionMode::kSpeculative
                                         : core::SessionMode::kAutoregressive,
                                max_context_)
                            .bytes()
                      : 0),
        // Runtime scratch is shared and already allocated at model load;
        // reserve its remaining lazy buffers once from aggregate capacity.
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= 8; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->config().GenerationVocabSize();
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    // The request keeps this table: a profile update after this point never
    // changes what it runs.
    const auto table = model_->Abliteration();
    // A request with LoRA adapters runs no dynamic detection: its
    // readmission would not carry them.
    auto prepared = SelectLora(
        SelectAbliteration(
            PrepareQwenPrompt(request, tokenizer_, encoder_, max_context_,
                              image_cache_, chat_family_),
            request, TableProfiles(table), request.lora.empty(), table),
        request, model_->Loras());
    // An unworkable combination is a 400 here, not a failure at admission.
    ValidateCombination(prepared.context.get());
    return prepared;
  }

  /// Plans a combination's device blocks (PlanAbliteration) without a
  /// session: throws std::invalid_argument for a set no session can run.
  void ValidateCombination(const TextPromptContext* context) const {
    const auto* selected =
        dynamic_cast<const AbliterationPromptContext*>(context);
    if (selected)
      model_->CheckAbliterationCombination(*selected->settings,
                                           selected->table.get());
  }

  static AbliterationProfileList TableProfiles(
      const std::shared_ptr<const models::qwen4exp::AbliterationTable>& table) {
    return table ? table->List() : AbliterationProfileList{};
  }

  [[nodiscard]] bool SupportsScoring() const override { return true; }
  [[nodiscard]] TextScoringPrompt PrepareScoring(
      const ChatRequest& request) const override {
    const auto table = model_->Abliteration();
    auto scoring = PrepareQwenScoring(
        request, tokenizer_, encoder_, max_context_, image_cache_,
        TableProfiles(table), table, chat_family_);
    scoring.prompt =
        SelectLora(std::move(scoring.prompt), request, model_->Loras());
    return scoring;
  }

  [[nodiscard]] std::vector<sampling::TokenLogprobs> ScoreTokens(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::span<const TextRunnerToken> tokens) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() > prompt.size())
      throw std::logic_error(
          "Qwen3.8-Flash-Next scoring state is past its prompt");
    std::vector<sampling::TokenLogprobs> scored;
    std::string error;
    if (!qfn.session().ScorePrompt(QwenFlashNextEngineTokens(prompt),
                                   QwenFlashNextEngineTokens(tokens), &scored,
                                   &error)) {
      qfn.set_position(0);
      throw std::runtime_error("Qwen3.8-Flash-Next scoring failed: " + error);
    }
    qfn.set_position(qfn.session().Position());
    return scored;
  }

  [[nodiscard]] std::size_t ScoringPackRows() const override {
    return QwenFlashNextSession::ScorePackRows(*model_);
  }

  // Requests whose rest fits one pass share prompt passes
  // (QwenFlashNextSession::ScoreBatch).
  void ScoreBatch(std::span<const TextRunnerScoring> requests) const override {
    std::vector<std::vector<std::int32_t>> prompts;
    std::vector<std::vector<std::int32_t>> tokens;
    std::vector<std::string> errors(requests.size());
    const auto ok = std::make_unique<bool[]>(requests.size());
    std::vector<QwenFlashNextSession::ScoreRequest> items;
    prompts.reserve(requests.size());
    tokens.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& qfn = RequireQwenFlashNextState(requests[i].state.get());
      prompts.push_back(QwenFlashNextEngineTokens(requests[i].prompt));
      tokens.push_back(QwenFlashNextEngineTokens(requests[i].tokens));
      items.push_back({&qfn.session(), prompts.back(), tokens.back(),
                       requests[i].scored, &errors[i], &ok[i]});
    }
    QwenFlashNextSession::ScoreBatch(items);
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& qfn = RequireQwenFlashNextState(requests[i].state.get());
      if (ok[i]) {
        qfn.set_position(qfn.session().Position());
        continue;
      }
      qfn.set_position(0);
      auto failure = std::make_exception_ptr(std::runtime_error(
          "Qwen3.8-Flash-Next scoring failed: " + errors[i]));
      if (!requests[i].failure)
        std::rethrow_exception(failure);
      *requests[i].failure = failure;
    }
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& session = RequireQwenFlashNextState(state).session();
    // The request's own snapshot of the profiles, never the current one.
    auto table = ContextAbliterationTable(context.get());
    session.ConfigureAbliteration(AbliterationSelected(context), table);
    session.ConfigureLora(LoraSelected(context));
    session.ConfigureVision(QwenPrompt(context));
    // Detection only for a request that left `abliteration` out; an
    // explicit ON or OFF and scoring requests run none.
    const bool detects =
        dynamic_cast<const DynamicAbliterationContext*>(context.get()) && table;
    session.ConfigureDynamicAbliteration(
        detects ? models::qwen4exp::Model::StartDynamicAbliteration(table)
                : nullptr,
        detects ? table : nullptr);
  }

  // A2: a profile detected on the last prompt row runs the request again as
  // an explicit ON request with the profile's defaults (the context
  // `{"abliteration":{"enabled":true,"profile":NAME}}` selects), sharing its
  // checkpoints.
  [[nodiscard]] std::shared_ptr<const TextPromptContext> PrefillReadmission(
      TextRunnerState& state,
      const std::shared_ptr<const TextPromptContext>& context) const override {
    if (!dynamic_cast<const DynamicAbliterationContext*>(context.get()))
      return nullptr;
    const auto report =
        RequireQwenFlashNextState(state).session().DynamicReport();
    if (!report || report->phase != "prefill" || report->triggered.empty())
      return nullptr;
    // The trigger's profile and its companions, each with its defaults: the
    // settings (and so the cache identity) of an explicit request naming
    // the same profiles.
    std::vector<models::qwen::AbliterationOverrides> set;
    for (const auto& name : report->triggered)
      set.push_back({.profile = name});
    // The profiles the detecting request was admitted with.
    const auto table = ContextAbliterationTable(context.get());
    auto on = AbliterationContext(
        context,
        models::qwen::ResolveAbliterationSet(TableProfiles(table), set), table);
    // std::invalid_argument: the scheduler keeps the request OFF
    // (`skipped: "union"`).
    ValidateCombination(on.get());
    return on;
  }

  [[nodiscard]] std::optional<AbliterationReport> DynamicAbliteration(
      TextRunnerState& state) const override {
    const auto report =
        RequireQwenFlashNextState(state).session().DynamicReport();
    if (!report)
      return std::nullopt;
    return AbliterationReport{
        .triggered = report->triggered,
        .crossed = report->crossed,
        .scores = report->scores,
        .max_scores = report->max_scores,
        .position = report->position
                        ? std::optional<std::size_t>(*report->position)
                        : std::nullopt,
        .phase = report->phase,
    };
  }

  // A detecting request reuses at most prompt.size() - 1 cached tokens: its
  // last prompt token must run the scored pass (an exact repeat of a cached
  // prompt would otherwise skip detection).
  [[nodiscard]] bool ReusesWholePrompt(
      const TextPromptContext* context) const override {
    return dynamic_cast<const DynamicAbliterationContext*>(context) == nullptr;
  }

  [[nodiscard]] bool LiveStateReusable(
      const TextRunnerState& state) const override {
    const auto* active =
        RequireQwenFlashNextState(state).session().ActiveAbliteration();
    return !(active && active->dynamic_from);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() != prefix.size()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next reused prefix does not match checkpoint");
    }
    qfn.session().ResetDraftPolicy();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (offset != qfn.position()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next prefill has no remaining input");
    }
    const std::size_t remaining = prompt.size() - offset;
    // A step whose budget allows more than a narrow pass (nothing decodes
    // beside it) takes a wide pass when its scratch can be mapped now.
    const std::size_t consumed = StepTokens(
        offset, max_input_tokens, remaining,
        StepCapacity(remaining, max_input_tokens, state.lone_prefill()));
    const std::size_t next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    // The next step most likely takes the same budget; its n-gram rows are
    // read during this one and used for the tokens it shares. A step ending
    // at a cache frontier continues into the pool's lookahead.
    const auto rest = next_position == prompt.size()
                          ? state.prefill_lookahead()
                          : prompt.subspan(next_position);
    const std::size_t after = rest.size();
    const auto next = QwenFlashNextEngineTokens(rest.subspan(
        0, std::min<std::size_t>(
               {max_input_tokens, after,
                StepCapacity(after, max_input_tokens, state.lone_prefill())})));
    std::string error;
    qfn.session().SetDynamicPromptLength(prompt.size());
    if (!qfn.session().Sync(prefix, &error, next)) {
      qfn.set_position(0);
      throw std::runtime_error("Qwen3.8-Flash-Next prefill failed: " + error);
    }
    qfn.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    const auto consumed = StepTokens(
        offset, budget, prompt.size() - offset,
        StepThrough(prompt.size() - offset, budget, state.lone_prefill()));
    if (boundary <= offset + 1 || boundary >= offset + consumed ||
        offset + consumed - boundary > model_->PrefillCheckpointTail())
      return std::nullopt;
    const auto bytes = qfn.session().PrefillCheckpointBytes(
        static_cast<std::uint32_t>(boundary));
    return bytes ? std::optional<std::size_t>(bytes) : std::nullopt;
  }

  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& capture)
      const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (!checkpoint || !capture || offset != qfn.position())
      throw std::logic_error("invalid component in-pass checkpoint request");
    const auto consumed = StepTokens(
        offset, budget, prompt.size() - offset,
        StepThrough(prompt.size() - offset, budget, state.lone_prefill()));
    const auto next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    double capture_ms = 0;
    qfn.session().SetDynamicPromptLength(prompt.size());
    try {
      qfn.adapter().PrefillThrough(
          qfn.slot(), prefix, static_cast<std::uint32_t>(boundary), [&] {
            const auto started = std::chrono::steady_clock::now();
            try {
              *checkpoint = capture();
            } catch (...) {
              // Optional retention may refuse; the complete live prefill is
              // valid.
              checkpoint->reset();
            }
            capture_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - started)
                              .count();
          });
    } catch (...) {
      qfn.set_position(0);
      throw;
    }
    qfn.set_position(next_position);
    return {.consumed_tokens = consumed,
            .decode_ready = next_position == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  // The engine stops before committing EOS when the request enables it.
  // Every returned token is committed work and is emitted exactly once.
  void ResolveStepTokens(
      QwenFlashNextTextRunnerState&, bool engine_stopped,
      std::span<const std::int32_t> tokens, TextDecodeStep* step,
      const QwenFlashNextSession::DecodeResult& decoded) const {
    step->stop = engine_stopped;
    step->terminal_logprobs = decoded.terminal_logprobs;
    step->selections.reserve(tokens.size());
    for (const std::int32_t token : tokens) {
      step->selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = model_->TokenText(token),
          .logprobs =
              decoded.logprobs.empty()
                  ? std::nullopt
                  : std::optional(decoded.logprobs.at(step->selections.size())),
      });
    }
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const auto logits = qfn.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error(
          "Qwen3.8-Flash-Next token selection has no logits");
    }
    const auto logical = model_->config().GenerationVocabSize();
    const auto token =
        static_cast<std::int32_t>(sampler.Sample(logits.first(logical)));
    const bool stop = EndsTurn(qfn, *model_, token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : model_->TokenText(token),
            .logprobs = sampling::CollectLogprobs(
                logits, token, sampler.config().logprobs, logical)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next token ID exceeds engine range");
    }
    auto& qfn = RequireQwenFlashNextState(state);
    std::string error;
    if (!qfn.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error("Qwen3.8-Flash-Next decode failed: " + error);
    }
    qfn.set_position(qfn.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!use_mtp_ || max_tokens == 1) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next MTP decode budget must be at least one token");
    }
    auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() >= max_context_) {
      return {.selections = {}, .stop = true};
    }
    const auto stats_before = qfn.session().Statistics();
    sampling::SamplerState working_sampler = sampler;
    QwenFlashNextSession::DecodeResult decoded;
    std::string error;
    // Use the same request policy as SelectNext and the batched MTP path.
    // The engine bounds the physical block and stops at EOS. Preserve the
    // remaining request budget so its policy can recognize a short tail.
    // A step taken while the scheduler holds another request never verifies
    // wide: the peer would wait for the whole pass.
    const auto residents = static_cast<std::uint32_t>(std::min<std::size_t>(
        qfn.resident_requests(), std::numeric_limits<std::uint32_t>::max()));
    if (!qfn.session().DecodeStep(max_tokens, working_sampler, &decoded, &error,
                                  qfn.stop_at_eos(), 1, residents)) {
      throw std::runtime_error("Qwen3.8-Flash-Next MTP decode failed: " +
                               error);
    }
    // The pool accepts the returned tokens once. Publish the RNG and residual
    // draw so the next batch retains the rejection-conditioned distribution.
    sampler.CopyDrawStateFrom(working_sampler);
    TextDecodeStep step;
    ResolveStepTokens(qfn, decoded.stop, decoded.tokens, &step, decoded);
    qfn.set_position(qfn.session().Position());
    const auto stats_after = qfn.session().Statistics();
    step.draft_rounds = stats_after.cycles - stats_before.cycles;
    step.draft_tokens = stats_after.drafted - stats_before.drafted;
    step.draft_accepted_tokens = stats_after.accepted - stats_before.accepted;
    step.lookup_tokens = stats_after.lookup - stats_before.lookup;
    step.lookup_accepted_tokens =
        stats_after.lookup_accepted - stats_before.lookup_accepted;
    return step;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2) {
      return TextModelRunner::AdvanceBatch(advances);
    }
    std::vector<QwenFlashNextSession::BatchOutcome> outcomes(advances.size());
    std::vector<QwenFlashNextSession::AdvanceRequest> requests;
    for (const auto& advance : advances) {
      if (advance.token > static_cast<TextRunnerToken>(
                              std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Flash-Next token exceeds engine range");
      }
      requests.push_back(
          {&RequireQwenFlashNextState(advance.state.get()).session(),
           static_cast<std::int32_t>(advance.token),
           &outcomes[requests.size()]});
    }
    std::string error;
    (void)QwenFlashNextSession::EvaluateBatch(requests, &error);
    for (std::size_t i = 0; i < advances.size(); ++i) {
      const auto& advance = advances[i];
      if (!outcomes[i].completed) {
        auto failure = std::make_exception_ptr(std::runtime_error(
            "Flash-Next advance failed: " + outcomes[i].error));
        if (!advance.failure)
          std::rethrow_exception(failure);
        *advance.failure = failure;
        continue;
      }
      auto& state = RequireQwenFlashNextState(advance.state.get());
      state.set_position(state.session().Position());
    }
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2 || !use_mtp_) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    const auto count = decodes.size();
    std::vector<sampling::SamplerState> samplers;
    std::vector<QwenFlashNextSession::DecodeResult> results(count);
    std::vector<QwenFlashNextSession::BatchOutcome> outcomes(count);
    std::vector<QwenFlashNextSession::SpeculativeStats> before;
    std::vector<QwenFlashNextSession::DecodeRequest> requests;
    samplers.reserve(count);
    before.reserve(count);
    requests.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      auto& state = RequireQwenFlashNextState(decodes[i].state.get());
      auto& session = state.session();
      auto& sampler = samplers.emplace_back(decodes[i].sampler.get());
      before.push_back(session.Statistics());
      requests.push_back({&session, decodes[i].max_tokens, &sampler,
                          &results[i], state.stop_at_eos(), &outcomes[i]});
    }
    std::string error;
    (void)QwenFlashNextSession::DecodeBatch(requests, &error);
    const auto active_count = static_cast<std::size_t>(std::count_if(
        results.begin(), results.end(),
        [](const auto& result) { return !result.tokens.empty(); }));
    std::vector<TextDecodeStep> steps(count);
    for (std::size_t i = 0; i < count; ++i) {
      if (!outcomes[i].completed) {
        steps[i].failure = std::make_exception_ptr(
            std::runtime_error("Flash-Next MTP failed: " + outcomes[i].error));
        continue;
      }
      auto& state = RequireQwenFlashNextState(decodes[i].state.get());
      decodes[i].sampler.get().CopyDrawStateFrom(samplers[i]);
      state.set_position(state.session().Position());
      auto& step = steps[i];
      ResolveStepTokens(state, results[i].stop, results[i].tokens, &step,
                        results[i]);
      if (active_count > 1 && !results[i].tokens.empty()) {
        step.execution_plan = {.kind = TextExecutionPlanKind::kBatched,
                               .physical_width = active_count};
      }
      const auto stats = state.session().Statistics();
      step.draft_rounds = stats.cycles - before[i].cycles;
      step.draft_tokens = stats.drafted - before[i].drafted;
      step.draft_accepted_tokens = stats.accepted - before[i].accepted;
      // A request whose peers dropped out runs a single-session step,
      // which can use prompt lookup.
      step.lookup_tokens = stats.lookup - before[i].lookup;
      step.lookup_accepted_tokens =
          stats.lookup_accepted - before[i].lookup_accepted;
    }
    return steps;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireQwenFlashNextState(state).position();
  }

  [[nodiscard]] TextRunnerNgramRows NgramRows(
      const TextRunnerState& state) const override {
    const auto totals =
        RequireQwenFlashNextState(state).session().NgramRowTotals();
    return {totals.rows, totals.dedup_rows, totals.cache_hits,
            totals.disk_reads};
  }

  // A prefill that ends without a decode step (cancelled, failed, or a stop
  // token sampled from its logits) keeps the wide pass scratch, since decode
  // steps release it. Idle, nothing will use it soon: give it back.
  void Idle() const override {
    if (const auto bytes = model_->ReleaseWidePasses(); bytes != 0)
      Logger::Info("prefill",
                   "event=wide_pass_released reason=idle bytes=" +
                       std::to_string(bytes) + " unmap_ms=" +
                       std::to_string(model_->WidePassStatus().unmap_ms));
  }

private:
  /// Model::StepCapacity, logging each mapping and refusal of the wide pass
  /// scratch.
  [[nodiscard]] std::size_t StepCapacity(std::size_t remaining,
                                         std::size_t budget, bool lone) const {
    const auto capacity =
        model_->StepCapacity(remaining, WideBudget(budget, lone));
    LogWidePasses();
    return capacity;
  }
  [[nodiscard]] std::size_t StepThrough(std::size_t remaining,
                                        std::size_t budget, bool lone) const {
    const auto through =
        model_->StepThrough(remaining, WideBudget(budget, lone));
    LogWidePasses();
    return through;
  }
  /// The budget the wide decision sees: only a lone step (nothing else in
  /// flight, TextRunnerState::lone_prefill) may exceed a narrow pass. A step
  /// beside others gives a mapped wide set back first, so their KV pages
  /// and snapshot pins are not refused while it is held; the next lone step
  /// maps it again.
  [[nodiscard]] std::size_t WideBudget(std::size_t budget, bool lone) const {
    if (lone)
      return budget;
    if (const auto bytes = model_->ReleaseWidePasses(); bytes != 0)
      Logger::Info("prefill",
                   "event=wide_pass_released reason=peers bytes=" +
                       std::to_string(bytes) + " unmap_ms=" +
                       std::to_string(model_->WidePassStatus().unmap_ms));
    return std::min<std::size_t>(budget, model_->PrefillThroughCapacity());
  }
  /// One line per mapping; a refusal only when its reason changes.
  void LogWidePasses() const {
    const auto status = model_->WidePassStatus();
    const bool mapped = status.maps != logged_wide_maps_;
    const bool refused = status.refusals != logged_wide_refusals_ &&
                         status.refused != logged_wide_refused_;
    logged_wide_maps_ = status.maps;
    logged_wide_refusals_ = status.refusals;
    if (mapped)
      logged_wide_refused_.clear();
    else if (refused)
      logged_wide_refused_ = status.refused;
    if (!mapped && !refused)
      return;
    Logger::Info(
        "prefill",
        std::string("event=wide_pass ") +
            (mapped ? "status=mapped"
                    : "status=refused reason=" + status.refused) +
            " rows=" + std::to_string(status.rows) +
            " bytes=" + std::to_string(status.bytes) +
            " device_free=" + std::to_string(status.device_free) +
            " host_available=" + std::to_string(status.host_available) +
            (mapped ? " map_ms=" + std::to_string(status.map_ms) +
                          " releases=" + std::to_string(status.releases) +
                          " last_unmap_ms=" + std::to_string(status.unmap_ms)
                    : ""));
  }
  mutable std::uint64_t logged_wide_maps_{0};
  mutable std::uint64_t logged_wide_refusals_{0};
  mutable std::string logged_wide_refused_;
  /// Tokens one prefill step takes from `offset`. A step the pass capacity
  /// ends before the prompt stops on a selection block (prefill_alignment),
  /// as the serving runner ends budget-limited ones, so the next step
  /// continues the prompt exactly from an unaligned reused frontier too.
  [[nodiscard]] std::size_t StepTokens(std::size_t offset, std::size_t budget,
                                       std::size_t remaining,
                                       std::size_t capacity) const noexcept {
    auto count = std::min({budget, remaining, capacity});
    const std::size_t ratio =
        std::max<std::uint32_t>(1, model_->config().compress_ratio);
    if (const auto over = (offset + count) % ratio;
        count < remaining && count > over)
      count -= over;
    return count;
  }
  std::shared_ptr<RequestMemoryBudget> image_memory_ =
      std::make_shared<RequestMemoryBudget>();
  std::shared_ptr<QwenFlashNextModel> model_;
  std::shared_ptr<hip::KvBlockPool> kv_pool_;
  bool use_mtp_;
  std::uint32_t max_draft_tokens_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
  cache::Identity component_identity_;
};
/// In-server activation collection (`--collect-dir`) on the loaded
/// Flash-Next model: collect.cpp's passes, one per scheduler idle turn
/// (TextGenerationScheduler::RunWhenIdle), on a session of its own that no
/// cache sees, abliteration OFF.
class FlashNextCollectionRunner final
    : public models::qwen4exp::ActivationCollectionRunner {
public:
  FlashNextCollectionRunner(WhenIdle idle, BetweenSteps between,
                            std::shared_ptr<QwenFlashNextModel> model)
      : idle_(std::move(idle)),
        between_(std::move(between)),
        model_(std::move(model)),
        shared_(std::make_shared<Shared>()) {}

  [[nodiscard]] CollectionModelIdentity Identity() const override {
    namespace fn = models::qwen4exp;
    const auto& config = model_->config();
    CollectionModelIdentity identity;
    identity.model_identity = model_->ArtifactIdentity();
    identity.device_code = core::ExecutableDeviceCodeSha256();
    const auto executable = platform::RunningExecutablePath();
    if (!executable)
      throw std::runtime_error("cannot identify the server executable");
    identity.executable_sha256 = crypto::Sha256FileHex(*executable);
    identity.hidden = config.hidden_size;
    identity.layers = config.num_layers;
    identity.max_context = model_->MaxContext();
    // collect.cpp loads FP16 K/V, the default HC mode, no YaRN, and prefill
    // passes of up to 4224 rows.
    if (model_->Kvarn())
      identity.deviations.push_back("kv-cache-type " +
                                    std::string(model_->KvCacheName()));
    if (model_->hc_mode() != fn::kDefaultHcMode)
      identity.deviations.push_back(
          "hc-mode " + std::string(fn::HcModeName(model_->hc_mode())));
    if (config.rope_scaling.Enabled())
      identity.deviations.push_back("yarn");
    if (model_->PrefillThroughCapacity() < 4224)
      identity.deviations.push_back("context below 4224 tokens");
    return identity;
  }

  [[nodiscard]] models::qwen4exp::CollectionPlan Plan(
      models::qwen4exp::CollectionMode mode,
      const json::Value& record) const override {
    return models::qwen4exp::PlanCollectionRecord(model_->tokenizer(), mode,
                                                  record, Context(mode));
  }

  [[nodiscard]] std::optional<std::vector<float>> Run(
      models::qwen4exp::CollectionMode mode,
      const models::qwen4exp::CollectionPlan& plan,
      const std::function<bool()>& cancelled,
      const std::function<void(std::string)>& step) override {
    namespace fn = models::qwen4exp;
    const auto& config = model_->config();
    auto record = std::make_shared<Record>(
        fn::CollectionFeeds(mode, plan),
        fn::CollectionReadout(mode, config.num_layers, config.hidden_size,
                              config.hc_count));
    record->readout.Begin(plan);
    const auto context = Context(mode);
    std::size_t passes = 0;
    while (!record->finished) {
      step(passes == 0 ? "waiting for an idle scheduler"
                       : "pass " + std::to_string(passes + 1) +
                             ", waiting for an idle scheduler");
      auto done = idle_([shared = shared_, record, model = model_, context] {
        RunPass(*shared, record, *model, context);
      });
      // A queued pass waits for the scheduler to be idle; poll for
      // cancellation meanwhile. An abandoned pass does nothing if it runs.
      while (done.wait_for(std::chrono::milliseconds(100)) !=
             std::future_status::ready) {
        if (cancelled()) {
          record->abandoned = true;
          return std::nullopt;
        }
      }
      done.get();
      ++passes;
      if (cancelled() && !record->finished) {
        record->abandoned = true;
        return std::nullopt;
      }
    }
    return record->readout.Finish(plan);
  }

  void Release() override {
    // The session's device memory is freed between steps.
    auto shared = shared_;
    try {
      between_([shared] {
        shared->session.reset();
        shared->context = 0;
      });
    } catch (const std::exception&) {
      // The scheduler is stopping or lost its device; a pass may still be
      // running on its thread. The session dies with the last task or
      // runner holding `shared_`, never under a running pass.
    }
  }

private:
  /// The session; only scheduler-thread tasks touch it.
  struct Shared {
    std::unique_ptr<QwenFlashNextSession> session;
    std::uint32_t context{0};
  };
  struct Record {
    Record(std::vector<models::qwen4exp::CollectionFeed> feeds,
           models::qwen4exp::CollectionReadout readout)
        : feeds(std::move(feeds)), readout(std::move(readout)) {}
    std::vector<models::qwen4exp::CollectionFeed> feeds;
    models::qwen4exp::CollectionReadout readout;
    std::size_t feed{0};
    /// Tokens of feeds[feed] the session holds.
    std::size_t fed{0};
    bool started{false};
    bool finished{false};
    std::atomic<bool> abandoned{false};
  };

  [[nodiscard]] std::uint32_t Context(
      models::qwen4exp::CollectionMode mode) const {
    return std::min(models::qwen4exp::CollectionContext(mode),
                    model_->MaxContext());
  }

  /// One trunk pass of `record` on the scheduler thread: exactly the pass
  /// collect.cpp's Sync runs at this point (Session::PrefillPassTokens).
  static void RunPass(Shared& shared, const std::shared_ptr<Record>& owned,
                      QwenFlashNextModel& model, std::uint32_t context) {
    auto& record = *owned;
    if (record.abandoned.load() || record.finished)
      return;
    std::string error;
    if (!shared.session || shared.context != context) {
      shared.session.reset();
      const auto mode = core::SessionMode::kAutoregressive;
      const std::size_t need = model.SessionBytes(mode, context);
      std::size_t free = 0, total = 0;
      // Room for the session beside what serving holds, with 1 GiB spare.
      if (hipMemGetInfo(&free, &total) == hipSuccess &&
          free < need + (std::size_t{1} << 30))
        throw std::runtime_error(
            "not enough free device memory for a collection session (needs " +
            std::to_string(need) + " bytes, " + std::to_string(free) +
            " free)");
      shared.session = model.CreateSession(mode, context, &error);
      if (!shared.session)
        throw std::runtime_error("collection session: " + error);
      shared.context = context;
    }
    auto& session = *shared.session;
    if (!record.started) {
      // collect.cpp: a fresh context per record, the projection OFF.
      session.Reset();
      session.ConfigureAbliteration(nullptr);
      session.ConfigureDynamicAbliteration(nullptr);
      // The observer keeps the record alive: an abandoned record's last
      // observer stays until the next record replaces it.
      session.SetActivationObserver(
          [owned](std::uint32_t layer, std::span<const float> rows) {
            owned->readout.Observe(layer, rows);
          },
          record.readout.all_rows());
      record.started = true;
    }
    const auto& feed = record.feeds[record.feed];
    const auto n = session.PrefillPassTokens(feed.tokens.size() - record.fed);
    record.readout.SetObserving(feed.observed);
    const bool ok = session.Sync(
        std::span<const std::int32_t>(feed.tokens).first(record.fed + n),
        &error);
    record.readout.SetObserving(false);
    if (!ok) {
      session.SetActivationObserver({});
      session.Reset();
      throw std::runtime_error("collection pass: " + error);
    }
    record.fed += n;
    if (record.fed == feed.tokens.size()) {
      ++record.feed;
      // The next feed extends this one (answers: the prompt's last token
      // and the answer follow the prompt without it).
      record.fed = record.feed < record.feeds.size() ? feed.tokens.size() : 0;
    }
    if (record.feed == record.feeds.size()) {
      record.finished = true;
      session.SetActivationObserver({});
    }
  }

  WhenIdle idle_;
  BetweenSteps between_;
  std::shared_ptr<QwenFlashNextModel> model_;
  std::shared_ptr<Shared> shared_;
};

std::vector<AbliterationInfo> UpdateProfiles(
    QwenFlashNextModel& model, std::string_view name,
    std::optional<std::string_view> body, const BetweenSteps& between) {
  namespace fn = models::qwen4exp;
  fn::AbliterationProfileSet profiles;
  try {
    if (body) {
      if (!models::qwen::ValidAbliterationProfileName(name))
        throw ProfileUpdateError(400, "invalid_profile_name",
                                 "a profile name is 1-64 letters, digits, '_', "
                                 "'-' or '.'");
      const auto& config = model.config();
      auto profile = std::make_shared<const fn::AbliterationProfile>(
          fn::AbliterationProfile::Parse(*body, std::string(name),
                                         config.hidden_size, config.num_layers,
                                         model.ArtifactIdentity()));
      profiles = fn::WithAbliterationProfile(model.AbliterationProfiles(),
                                             std::move(profile));
    } else {
      profiles =
          fn::WithoutAbliterationProfile(model.AbliterationProfiles(), name);
    }
    // A remaining profile's trigger.with may still name it.
    (void)fn::PlanAbliterationTriggers(profiles);
  } catch (const std::out_of_range& e) {
    throw ProfileUpdateError(404, "unknown_abliteration_profile", e.what());
  } catch (const std::invalid_argument& e) {
    throw ProfileUpdateError(400, "invalid_abliteration", e.what());
  }
  // Device rows are written and the table swapped between scheduler steps,
  // never while a pass runs or a graph is recorded.
  try {
    between([&] { model.ReplaceAbliteration(profiles); });
  } catch (const std::invalid_argument& e) {
    throw ProfileUpdateError(400, "invalid_abliteration", e.what());
  } catch (const std::length_error& e) {
    throw ProfileUpdateError(409, "profile_rows_busy", e.what());
  } catch (const std::exception& e) {
    throw ProfileUpdateError(503, "model_unavailable", e.what());
  }
  return DescribeAbliteration(ListProfiles(profiles));
}
bool FingerprintArtifactFile(std::string_view label,
                             const std::filesystem::path& path,
                             std::string* fingerprint, std::string* error) {
  std::string open_error;
  const auto reader = cli::OpenModelArtifact(path, &open_error);
  if (reader == nullptr) {
    SetError(error, std::string("Failed to open ") + std::string(label) +
                        " model for fingerprinting: " + open_error);
    return false;
  }
  return FingerprintArtifact(label, *reader, fingerprint, error,
                             models::qwen::ArtifactIdentity);
}

/// A drafter GGUF as FingerprintArtifactFile; a DFlash-2 Hugging Face
/// checkpoint by the bytes of its model.safetensors and config.json.
bool FingerprintDraftArtifact(std::string_view label,
                              const std::filesystem::path& path,
                              std::string* fingerprint, std::string* error) {
  if (!gufo::speculative::IsSafetensorsDraft(path))
    return FingerprintArtifactFile(label, path, fingerprint, error);
  std::error_code ec;
  const bool directory = std::filesystem::is_directory(path, ec);
  const auto root = directory ? path : path.parent_path();
  try {
    const std::string parts =
        "dflash2-safetensors-v1\n" +
        crypto::Sha256FileHex(directory ? path / "model.safetensors" : path) +
        "\n" + crypto::Sha256FileHex(root / "config.json");
    *fingerprint = crypto::Sha256Hex(std::span(
        reinterpret_cast<const std::uint8_t*>(parts.data()), parts.size()));
  } catch (const std::exception& e) {
    SetError(error, std::string("Failed to fingerprint ") + std::string(label) +
                        " checkpoint: " + e.what());
    return false;
  }
  Logger::Info("engine", "Fingerprinted " + std::string(label) +
                             " checkpoint (safetensors)");
  return true;
}
bool Install(std::shared_ptr<models::qwen4exp::Model> model,
             const TextModelSpec& spec, LoadedTextModel& loaded,
             std::string* error) {
  auto max_context = spec.max_context;
  if (model == nullptr) {
    SetError(error, "Qwen3.8-Flash-Next model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  if (spec.session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(
        error,
        "HTTP context exceeds the loaded Qwen3.8-Flash-Next model context");
    return false;
  }
  const bool speculative =
      spec.speculative_config.backend != TextSpeculativeBackend::kDisabled;
  if (speculative &&
      !(spec.speculative_config.backend == TextSpeculativeBackend::kMtp &&
        model->HasMtp()) &&
      !(spec.speculative_config.backend == TextSpeculativeBackend::kDFlash &&
        model->HasDFlash())) {
    SetError(error,
             "Flash-Next MTP or DFlash-2 requires a model loaded with its "
             "drafter");
    return false;
  }
  if (speculative && (spec.speculative_config.max_draft_tokens == 0 ||
                      spec.speculative_config.min_draft_tokens != 1)) {
    SetError(error,
             "Qwen3.8-Flash-Next MTP and DFlash2 draft a fixed chain; custom "
             "draft floors are unsupported");
    return false;
  }
  if (DiskCacheEnabled(spec.disk_cache_config) &&
      (!IsSha256Hex(spec.disk_cache_config.model_artifact_fingerprint) ||
       (speculative &&
        !IsSha256Hex(
            spec.disk_cache_config.draft_model_artifact_fingerprint)) ||
       spec.disk_cache_config.capacity_bytes == 0)) {
    SetError(error,
             "Qwen3.8-Flash-Next persistent disk cache configuration is "
             "invalid");
    return false;
  }
  try {
    PrepareVision(model->VisionEncoder());
    loaded.preset = sampling::TextModelPreset::kQwen38;
    loaded.supports_images = model->VisionEncoder() != nullptr;
    loaded.abliteration =
        DescribeAbliteration(ListProfiles(model->AbliterationProfiles()));
    loaded.collection = [model](WhenIdle idle, BetweenSteps between) {
      return std::make_shared<FlashNextCollectionRunner>(
          std::move(idle), std::move(between), model);
    };
    if (model->AbliterationUpdatable())
      loaded.update_profiles = [model](auto name, auto body,
                                       const BetweenSteps& between) {
        return UpdateProfiles(*model, name, body, between);
      };
    loaded.loras = model->Loras();
    loaded.supports_typical_acceptance =
        spec.speculative_config.backend == TextSpeculativeBackend::kMtp;
    loaded.hc_mode = models::qwen4exp::HcModeName(model->hc_mode());
    loaded.runner = std::make_shared<QwenFlashNextTextRunner>(
        std::move(model), max_context, speculative,
        spec.speculative_config.max_draft_tokens,
        spec.disk_cache_config.model_artifact_fingerprint,
        spec.disk_cache_config.draft_model_artifact_fingerprint,
        spec.kv_pool_bytes);
    loaded.supports_logit_bias = true;
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}
}  // namespace
std::shared_ptr<TextModelRunner> CreateQwenFlashNextTextRunner(
    std::shared_ptr<models::qwen4exp::Model> model, std::uint32_t max_context) {
  return std::make_shared<QwenFlashNextTextRunner>(std::move(model),
                                                   max_context, false, 0);
}
TextModelBuilder BindTextModel(std::shared_ptr<models::qwen4exp::Model> model) {
  return
      [model = std::move(model)](const TextModelSpec& spec,
                                 LoadedTextModel& loaded, std::string* error) {
        return Install(model, spec, loaded, error);
      };
}
namespace qwen4exp_factory {
int Benchmark(std::shared_ptr<models::qwen4exp::Model>, TextModelReader,
              const TextModelSpec&,
              const std::optional<models::qwen4exp::RopeScaling>&);

bool Open(TextModelReader reader, const TextModelSpec& requested,
          LoadedTextModel& loaded, std::string* error) {
  auto spec = requested;
  if (spec.benchmark)
    spec.max_context = spec.benchmark->Context(true);
  if (!spec.max_context)
    spec.max_context =
        reader->GetMetadataUint32("qwen4exp.context_length").value_or(0);
  std::string load_error;
  const auto profile_files =
      adapt::ListAbliterationProfiles(spec.abliteration_profiles);
  const auto hc = spec.model_options.find("hc-mode");
  const auto hc_mode = hc == spec.model_options.end()
                           ? std::nullopt
                           : models::qwen4exp::ParseHcMode(hc->second);
  const auto qwen4exp_native_context =
      reader->GetMetadataUint32("qwen4exp.context_length").value_or(0);
  const auto max_context = spec.max_context;
  // Static YaRN changes every request, so a context above Flash-Next's
  // native one needs --enable-yarn. Checked before any weights load.
  std::optional<models::qwen4exp::RopeScaling> rope_scaling;
  if (!models::qwen4exp::ResolveRopeScaling(
          max_context, qwen4exp_native_context, spec.enable_yarn, &rope_scaling,
          error)) {
    return false;
  }
  const bool mtp =
      spec.speculative_config.backend == TextSpeculativeBackend::kMtp;
  const bool dflash =
      spec.speculative_config.backend == TextSpeculativeBackend::kDFlash;
  if (spec.speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      !mtp && !dflash) {
    SetError(error,
             "Qwen3.8-Flash-Next HTTP models support MTP (--speculative mtp "
             "--mtp-model) or DFlash2 (--speculative dflash2 "
             "--dflash-model) speculative decoding");
    return false;
  }
  if ((mtp || dflash) && spec.speculative_config.draft_model_path.empty()) {
    SetError(error, mtp ? "Qwen3.8-Flash-Next MTP HTTP decoding requires "
                          "--mtp-model"
                        : "Qwen4 DFlash2 HTTP decoding requires "
                          "--dflash-model");
    return false;
  }
  if ((mtp || dflash) && (spec.speculative_config.max_draft_tokens == 0 ||
                          spec.speculative_config.min_draft_tokens != 1)) {
    SetError(error,
             "Flash-Next MTP and DFlash2 require a positive draft limit and "
             "--min-draft-tokens 1");
    return false;
  }
  // The compiled Qwen3.8 or Qwen4 chat template renders through the
  // artifact's own tokenizer (the same vocabulary as Qwen3.8).
  if (spec.uses_chat_template && !spec.benchmark) {
    if (!tokenization::QwenChatTemplate::ValidateGgufTemplate(*reader,
                                                              &load_error)) {
      SetError(error, "Unsupported qwen4exp chat template: " + load_error);
      return false;
    }
    // `qwen4exp` carries Qwen3.8-Flash-Next and Qwen4: the prompt formatter
    // the chat template selects must be the one the profile runs with
    // (ProfileTraits::chat_family). Checked before the heavy model creation;
    // Model::Load reports a file whose metadata does not parse.
    if (const auto profile_config =
            models::qwen4exp::Config::FromGguf(*reader, true);
        profile_config &&
        models::qwen4exp::Traits(profile_config->profile).chat_family !=
            tokenization::QwenChatTemplate::FamilyFromGguf(*reader)) {
      SetError(error,
               "qwen4exp chat template does not match the model geometry (" +
                   std::string(
                       models::qwen4exp::ProfileName(profile_config->profile)) +
                   "): refusing to format prompts with the wrong family");
      return false;
    }
  }
  const int kv_bits = cli::SymmetricKvBits(spec.kv_cache_type);
  // The model owns prefill geometry for both bulk and scheduled requests.
  auto model = models::qwen4exp::Model::Load(
      spec.path,
      models::qwen4exp::ModelOptions{
          .max_context = max_context,
          .mtp_model_path =
              spec.speculative_config.backend == TextSpeculativeBackend::kMtp
                  ? spec.speculative_config.draft_model_path
                  : std::string{},
          .dflash_model_path =
              spec.speculative_config.backend == TextSpeculativeBackend::kDFlash
                  ? spec.speculative_config.draft_model_path
                  : std::string{},
          .dflash_policy = spec.speculative_config.dflash_policy,
          .max_draft_tokens = spec.speculative_config.max_draft_tokens,
          .vision_model_path = spec.vision_model_path,
          .decode_concurrency = static_cast<std::uint32_t>(
              std::clamp<std::size_t>(spec.session_count, 1, 8)),
          .rope_scaling = rope_scaling,
          .kvarn = kv_bits != 0,
          .kvarn_bits = kv_bits ? kv_bits : 4,
          .recurrent_state =
              spec.recurrent_state == cli::RecurrentStateType::kFp16
                  ? models::qwen4exp::rocm::GdnStateFormat::kFp16
                  : models::qwen4exp::rocm::GdnStateFormat::kFp32,
          .abliteration_profiles = profile_files,
          .abliteration_updates = spec.profile_updates,
          .lora = spec.lora,
          .hc_mode = hc_mode.value_or(models::qwen4exp::kDefaultHcMode),
          // A session alone on the server takes 14K-row passes and plans
          // its captures around them. With several sessions a prompt step
          // goes wide only when the scheduler finds it lone
          // (lone_prefill_tokens), so a request arriving meanwhile waits
          // for at most one 6,144-row pass, and plans keep narrow passes.
          .wide_pass_rows = spec.session_count <= 1
                                ? models::qwen4exp::kWidePassRows
                                : models::qwen4exp::kLoneWidePassRows,
          .plan_wide_passes = spec.session_count <= 1,
      },
      &load_error);
  if (model == nullptr) {
    SetError(error, "Failed to create Qwen3.8-Flash-Next model: " + load_error);
    return false;
  }
  if (spec.benchmark) {
    loaded.benchmark = [model, reader, spec, rope_scaling] {
      return Benchmark(model, reader, spec, rope_scaling);
    };
    return true;
  }
  // Wide prompt passes map their scratch only when the host can still pin
  // it: the cgroup-aware reading the snapshot budgets use.
  model->SetHostAvailableSampler([] { return HostAvailableBytes(); });
  {
    const auto wide = model->WidePassStatus();
    Logger::Info("loader",
                 "event=wide_pass_scratch rows=" + std::to_string(wide.rows) +
                     " bytes=" + std::to_string(wide.bytes) +
                     (wide.rows != 0 ? "" : " unavailable=" + wide.refused));
  }
  Logger::Info("loader",
               "event=decode_overlap " + model->DecodeOverlapSummary());
  // Wide copy verification (Executor::ForwardWide) reserves its lazy
  // segment scratch beside the sessions (ResourceClaim). Narrow the width
  // until the configured sessions fit, rather than refusing a session
  // count the ordinary verifier width fits.
  if (std::size_t free_bytes = 0, total_bytes = 0;
      spec.speculative_config.backend == TextSpeculativeBackend::kMtp &&
      hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
    const std::size_t sessions = std::max<std::size_t>(spec.session_count, 1);
    for (std::uint32_t rows = models::qwen4exp::Model::kWideCopyRows;;
         rows -= 8) {
      model->LimitCopyRows(rows);
      if (rows == 8 ||
          sessions * model->SessionBytes(core::SessionMode::kSpeculative,
                                         max_context) +
                  model->DeferredScratchBytes() <=
              free_bytes)
        break;
    }
  }
  // Allocate the decode batch and wide verification scratch before any
  // session, so no decode pass allocates device memory. What it allocates
  // leaves DeferredScratchBytes, so the budgets keep their totals. On
  // failure the passes still allocate on first use.
  {
    const auto deferred = model->DeferredScratchBytes();
    std::string reserve_error;
    const bool reserved = model->ReserveDecodeScratch(&reserve_error);
    if (reserved)
      Logger::Info("loader", "event=decode_scratch_reserved bytes=" +
                                 std::to_string(deferred -
                                                model->DeferredScratchBytes()) +
                                 " " + Logger::MemoryStatus());
    else
      Logger::Warn("loader",
                   "event=decode_scratch_reserved status=deferred reason=" +
                       reserve_error);
    // One short request on a temporary session loads the kernels' code
    // objects and grows the first-use arenas before the server reports
    // ready (Model::WarmUp); serving sessions are untouched. Skipped when
    // the decode scratch could not be reserved: the warm-up would then
    // allocate it here instead of where the budgets expect.
    if (reserved) {
      const auto started = std::chrono::steady_clock::now();
      std::string warm_error;
      const bool warmed = model->WarmUp(&warm_error);
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - started)
                            .count();
      if (warmed)
        Logger::Info("loader", "event=warmup ms=" + std::to_string(ms) + " " +
                                   Logger::MemoryStatus());
      else
        Logger::Warn("loader",
                     "event=warmup status=failed ms=" + std::to_string(ms) +
                         " reason=" + warm_error);
    }
  }
  Logger::Info("loader",
               "event=hc_mode mode=" +
                   std::string(models::qwen4exp::HcModeName(model->hc_mode())));
  if (rope_scaling) {
    Logger::Info(
        "loader",
        "event=yarn factor=" + std::to_string(rope_scaling->factor) +
            " original_context=" + std::to_string(qwen4exp_native_context) +
            " context=" + std::to_string(max_context));
  }
  // RAM checkpoints cannot outlive this loaded model. Their process-local
  // identity is sufficient; hashing every shard here adds a complete model
  // read on each fresh container start even when disk caching is disabled.
  if (DiskCacheEnabled(spec.disk_cache_config) &&
      spec.disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact("Qwen3.8-Flash-Next", *reader,
                           &spec.disk_cache_config.model_artifact_fingerprint,
                           error, models::qwen::ArtifactIdentity)) {
    return false;
  }
  if (DiskCacheEnabled(spec.disk_cache_config) &&
      (spec.speculative_config.backend == TextSpeculativeBackend::kMtp ||
       spec.speculative_config.backend == TextSpeculativeBackend::kDFlash) &&
      spec.disk_cache_config.draft_model_artifact_fingerprint.empty() &&
      !(spec.speculative_config.backend == TextSpeculativeBackend::kMtp
            ? FingerprintArtifactFile(
                  "Qwen3.8-Flash-Next MTP",
                  spec.speculative_config.draft_model_path,
                  &spec.disk_cache_config.draft_model_artifact_fingerprint,
                  error)
            : FingerprintDraftArtifact(
                  "Qwen3.8-Flash-Next DFlash-2",
                  spec.speculative_config.draft_model_path,
                  &spec.disk_cache_config.draft_model_artifact_fingerprint,
                  error))) {
    return false;
  }
  return Install(std::move(model), spec, loaded, error);
}
}  // namespace qwen4exp_factory

}  // namespace gufo::server
