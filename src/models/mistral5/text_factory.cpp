// The Mistral 5 text runner: Tekken tokenization, the tekken v15 chat
// framing and one device session per cache slot. Sessions run one request
// each, prefill in chunks of the load's chunk rows and decode one token per
// pass, or with --speculative mtp one MTP cycle per step (mtp_cycle.hpp).
// The cache keeps each slot's continuation (continuation_adapter.hpp): prompt
// checkpoints, forks and prefix reuse, in RAM or on disk. Slots of a pool
// (-j N) are sessions on their own streams; the decode steps of up to N of
// them run as one batched pass (Session::ForwardBatch): decode rows, or each
// request's MTP verification rows after its drafts.

#include <algorithm>
#include <chrono>
#include <optional>
#include <stdexcept>

#include "src/core/gguf_identity.hpp"
#include "src/core/json_constraint.hpp"
#include "src/core/logging.hpp"
#include "src/core/text/hip_text_runner.hpp"
#include "src/core/text/model_load.hpp"
#include "src/kernels/rocm/kv/cell.hpp"
#include "src/models/mistral5/chat_template.hpp"
#include "src/models/mistral5/continuation_adapter.hpp"
#include "src/models/mistral5/image.hpp"
#include "src/models/mistral5/mtp_cycle.hpp"
#include "src/models/mistral5/native_checkpoint.hpp"
#include "src/models/mistral5/runtime/executor.hpp"
#include "src/models/mistral5/text_entry.hpp"

namespace gufo::server::mistral5_factory {
namespace {

namespace m5 = models::mistral5;
namespace rt = models::mistral5::runtime;

/// Sessions with the MTP module also hold its attention cache and owed
/// entries.
constexpr std::string_view kStateAbi = "mistral5-rocm-session-v2";
constexpr std::string_view kMtpStateAbi = "mistral5-rocm-session-mtp-v2";

/// One request's view of its cache slot: the slot's session and logits,
/// and the request's MTP width history.
class State final : public PositionedTextRunnerState {
public:
  State(m5::ContinuationSlot& slot, cache::Adapter& adapter)
      : slot_(&slot), adapter_(&adapter) {}
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled_ = check;
  }
  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    chain.reset();
    prompt.reset();
    features.clear();
    position_ = 0;
  }
  void ReconcileCheckpoint(std::size_t restored) override {
    if (slot_->Execute().position() != restored)
      throw std::logic_error(
          "Mistral 5: restored position does not match the cache frontier");
    set_position(restored);
  }
  /// The session for a model call (ContinuationSlot::Execute).
  [[nodiscard]] rt::Session& session() { return slot_->Execute(); }
  /// The F32 logits of the last row run; empty before the prompt's end.
  [[nodiscard]] std::vector<float>& logits() { return slot_->logits; }
  [[nodiscard]] const std::vector<float>& logits() const {
    return slot_->logits;
  }
  /// The request's MTP width history (MTP loads only), started by its
  /// prompt's first chunk or its reused prefix.
  std::optional<m5::MtpChainState> chain;
  std::shared_ptr<const m5::ImagePrompt> prompt;
  std::vector<rt::EncodedImage> features;
  // Keep only images touched by this pass. A prefix hit beyond an image
  // never runs its encoder. The same image can straddle several passes.
  void PrepareImages(const rt::DeviceModel& model, std::size_t begin,
                     std::size_t end) {
    if (!prompt)
      return;
    std::erase_if(features, [&](const auto& img) {
      return img.first + std::size_t{img.rows} * (img.cols + 1) <= begin;
    });
    for (const auto& image : prompt->images) {
      if (image.first >= end)
        break;
      if (image.first + image.grid.Tokens() <= begin ||
          (!features.empty() && image.first <= features.back().first))
        continue;
      if (cancelled_ && cancelled_())
        throw rt::VisionCancelled();
      const auto pixels = image.Pixels(*rt::ConfigOf(model).vision);
      features.push_back(rt::VisionOf(model)->Encode(
          image.first, image.grid.cols, image.grid.rows, pixels->rgb,
          session().stream(), cancelled_));
    }
  }

private:
  CancellationCheck cancelled_;
  m5::ContinuationSlot* slot_;
  cache::Adapter* adapter_;
};

class Runner final : public HipTextModelRunner {
public:
  Runner(std::shared_ptr<const rt::DeviceModel> model,
         std::unique_ptr<tokenization::TekkenTokenizer> tokenizer,
         std::uint32_t max_context, std::string model_id,
         std::uint32_t draft_tokens, core::speculative::WidthMode width_mode,
         std::string_view artifact_fingerprint)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        template_(*tokenizer_),
        max_context_(max_context),
        model_id_(std::move(model_id)),
        draft_tokens_(draft_tokens),
        width_mode_(width_mode) {
    if (const auto& v = rt::ConfigOf(*model_).vision) {
      template_.CheckImageTokens(*v);
      const auto pixels = std::size_t{v->max_image_size} * v->max_image_size;
      image_cache_ = std::make_unique<m5::ImageCache>(
          pixels * 3 * sizeof(float) * rt::kSessionsBeside);
    }
    tool_format_ = m5::kToolFormat;
    continue_final_message_ = true;
    // The model always reasons (ResolveReasoningEffort).
    reasoning_can_be_disabled_ = false;
    // A constrained answer (response format, tool arguments) follows the
    // thought the model opens itself, as its generated text spells it
    // (DecodeGenerated); without it the grammar forbade the thought.
    reasoning_markup_ =
        ReasoningGrammarMarkup{.open = "<think>", .close = "</think>"};
    // Budget tags in the same spelling (TokenizeMarkup reads them as
    // [THINK] / [/THINK]); a call opener in a thought also ends it, so a
    // spent budget never forces [/THINK] into a call.
    reasoning_tags_ = {
        "<think>",
        "</think>",
        {"</think>", tokenization::NamedJsonToolSyntax::kCallOpen}};
    vocab_size_ = rt::ConfigOf(*model_).vocab;
    // Every session decoding takes one batched pass; a one-token budget has
    // no drafts to verify and decodes autoregressively.
    const auto batch = rt::BatchSessionsOf(*model_);
    SetBatchWidth(batch);
    verification_width_ = draft_tokens_ ? batch : 0;
    single_token_ar_ = true;
    identity_ = m5::ContinuationIdentity(
        m5::LayoutOf(*model_), {.artifact_fingerprint = artifact_fingerprint,
                                .process_instance = model_.get(),
                                .nibbles = rt::NibblesOf(*model_),
                                .draft_tokens = draft_tokens_});
    // Durable checkpoints need the checkpoint's file identity; process-local
    // ones live as long as this model.
    if (!artifact_fingerprint.empty())
      persistence_ = TextRunnerPersistenceDescriptor{
          identity_, m5::kContinuationStateAbiVersion};
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const auto bits = rt::KvarnBitsOf(*model_);
    return {.model_id = model_id_,
            .state_abi = std::string(StateAbi()),
            .max_context = max_context_,
            .kv_cache_type =
                std::string(hip::attention::KvCacheTypeName(bits != 0, bits)),
            .kv_layout_version = 1,
            .capabilities =
                TextRunnerCapabilities{
                    .incremental_prefill = true,
                    .snapshot = true,
                    .fork = true,
                    .final_token_advance_required = false,
                    // A token's piece is its bytes (DecodeGenerated): the
                    // pieces concatenate to the decoded whole, so stop
                    // sequences can cut the streamed text.
                    .incremental_text_is_exact = true,
                    // MTP loads decode by cycles (Verify), every
                    // session's in one target pass.
                    .multi_token_decode = draft_tokens_ != 0,
                    .batched_multi_token_decode = draft_tokens_ != 0,
                    .batched_multi_token_decode_max_width = verification_width_,
                    .prefix_reuse = true,
                    .partial_prefill_retention = true,
                    .prefill_rollback = true},
            .persistence = persistence_};
  }
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return HipSessionClaim(
        {.resident_weights_bytes = rt::ResidentBytes(*model_),
         .per_request_state_bytes = rt::Session::DeviceBytes(*model_)});
  }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger&) const override {
    return CreateHipComponentCacheResources(
        std::make_unique<m5::ContinuationAdapter>(model_, identity_),
        [budget = image_memory_, model = model_] {
          const auto held = budget->ReservedBytes();
          auto* tower = rt::VisionOf(*model);
          return held + (held && tower ? tower->PendingBytes() : 0);
        });
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& cache = dynamic_cast<m5::ContinuationAdapter&>(adapter);
    return std::make_unique<State>(cache.SlotOf(slot, model_.get()), adapter);
  }
  [[nodiscard]] std::string_view NativeReasoningEffort(
      const ReasoningOptions& reasoning) const override {
    return m5::EffortName(m5::ResolveReasoningEffort(reasoning));
  }
  /// The model opens its thought itself (kAuto); a continued reply resumes
  /// the phase it left off in.
  [[nodiscard]] OutputPhase InitialOutputState(
      const ChatRequest& request) const override {
    if (!request.continue_final_message)
      return OutputPhase::kAuto;
    return request.continue_final_reasoning ? OutputPhase::kReasoning
                                            : OutputPhase::kContent;
  }
  /// A prompt pass computes logits only at its prompt's end.
  [[nodiscard]] bool HasDecodeFrontier(
      const TextRunnerState& base) const override {
    return !base.As<State>().logits().empty();
  }
  /// A reused prefix starts the request's MTP width history afresh.
  void PreparePrefixReuse(
      TextRunnerState& base,
      std::span<const TextRunnerToken> prefix) const override {
    auto& state = base.As<State>();
    if (state.CheckpointPosition() != prefix.size())
      throw std::logic_error(
          "Mistral 5: the reused prefix does not match the session");
    if (draft_tokens_)
      state.chain.emplace(draft_tokens_, width_mode_, *measures_);
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<std::uint32_t> ids;
    tokenizer_->Encode(text, &ids);
    return {ids.begin(), ids.end()};
  }
  /// The reasoning and tool-call markers as the special tokens the model
  /// writes ([THINK], [/THINK], ...), not their text.
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeMarkup(
      std::string_view text) const override {
    std::vector<std::uint32_t> ids;
    template_.EncodeGenerated(text, &ids);
    return {ids.begin(), ids.end()};
  }
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    return Render(request, false, {}).tokens;
  }
  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request,
      const std::function<bool()>& cancelled = {}) const override {
    return Render(request, true, cancelled);
  }
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    return Render(request, false, {}).tokens.size();
  }
  void SetPromptContext(
      TextRunnerState& base,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& state = base.As<State>();
    state.features.clear();
    state.prompt = std::dynamic_pointer_cast<const m5::ImagePrompt>(context);
    if (context && (!state.prompt || !rt::VisionOf(*model_)))
      throw std::invalid_argument("Mistral 5: unexpected prompt context");
  }
  RequestMemoryClaim RequestMemoryClaimFor(
      const TextPromptContext* context) const override {
    const auto* prompt = dynamic_cast<const m5::ImagePrompt*>(context);
    if (!prompt || prompt->images.empty())
      return {};
    auto* encoder = rt::VisionOf(*model_);
    if (!encoder)
      throw std::invalid_argument("Mistral 5: no vision encoder");
    const auto& c = rt::ConfigOf(*model_);
    RequestMemoryClaim claim;
    std::size_t cells = 0, largest = 0;
    for (const auto& span : prompt->images) {
      const auto grid = span.grid;
      cells += grid.Features();
      largest = std::max(largest, grid.Features());
      claim.scratch_bytes = std::max(
          claim.scratch_bytes, encoder->ScratchBytes(grid.cols, grid.rows));
    }
    // Only a pass's images are live. At most two can straddle its edges.
    const auto peak = std::min(cells, rt::ChunkRowsOf(*model_) + 2 * largest);
    claim.persistent_bytes = peak * c.hidden * sizeof(float);
    return claim;
  }
  // Admission retries re-read this even if the request's claim was cached.
  std::size_t DeferredRequestBytes() const override {
    auto* tower = rt::VisionOf(*model_);
    return tower ? tower->PendingBytes() : 0;
  }
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    if (request.raw_prompt)
      return *request.raw_prompt;
    std::string text;
    tokenizer_->Decode(Render(request, false, {}).tokens, &text,
                       tokenization::TekkenTokenizer::SpecialRender::kSpelling);
    return text;
  }
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::vector<std::uint32_t> ids(tokens.begin(), tokens.end());
    std::string text;
    template_.DecodeGenerated(ids, &text);
    return text;
  }
  [[nodiscard]] bool IsControlToken(TextRunnerToken token) const override {
    return token < tokenizer_->special_count() &&
           tokenizer_->special(token).control;
  }
  [[nodiscard]] std::optional<std::size_t> CountReasoningTokens(
      std::span<const TextRunnerToken> tokens,
      OutputPhase initial) const override {
    return template_.CountReasoningTokens(tokens, initial);
  }
  /// The pieces the serving scanners see (DecodeGenerated), end of turn as
  /// the stop.
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        vocab_size_, [this](std::uint32_t id) {
          sampling::ConstraintVocabulary::Piece piece;
          const std::uint32_t one[]{id};
          template_.DecodeGenerated(one, &piece.text);
          piece.stop = id == template_.eos();
          return piece;
        });
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& base, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      const PrefillCheckpoint* checkpoint) const override {
    if (checkpoint)
      throw std::logic_error("Mistral 5 takes no in-pass prefill checkpoints");
    auto& state = base.As<State>();
    auto& session = state.session();
    // A prompt from its first token starts an empty session; any other
    // frontier must be where the session stands.
    if (offset == 0 && session.position() != 0)
      session.Reset();
    if (offset == 0 && draft_tokens_)
      state.chain.emplace(draft_tokens_, width_mode_, *measures_);
    if (offset != state.CheckpointPosition() || offset != session.position() ||
        offset >= prompt.size() || prompt.size() > max_context_)
      throw std::invalid_argument("Mistral 5: invalid prefill frontier");
    const auto count = std::min<std::size_t>(
        {budget, prompt.size() - offset, session.chunk_rows()});
    if (!count)
      throw std::invalid_argument("Mistral 5: empty prefill step");
    const auto ids = Ids(prompt.subspan(offset, count));
    const bool end = offset + count == prompt.size();
    std::vector<float> logits(end ? vocab_size_ : 0);
    // Vision can yield while the entry frontier is still intact. Once a
    // language pass starts, finish it before honouring cancellation.
    try {
      state.PrepareImages(*model_, offset, offset + count);
    } catch (const rt::VisionCancelled&) {
      state.features.clear();
      return {.interrupted = true};
    }
    state.logits().clear();
    session.Forward(ids, {.logits = end ? logits.data() : nullptr},
                    state.features);
    if (end && state.prefill_lookahead().empty())
      state.features.clear();
    state.logits() = std::move(logits);
    state.set_position(offset + count);
    return {.consumed_tokens = count, .decode_ready = end};
  }
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& base, sampling::SamplerState& sampler) const override {
    auto& state = base.As<State>();
    if (state.logits().empty())
      throw std::logic_error("Mistral 5: no frontier logits to select from");
    const auto token = sampler.Sample(state.logits());
    return {.stop = state.stop_at_eos() && token == template_.eos(),
            .token = token,
            .piece = Decode(std::span(&token, 1)),
            .logprobs = sampling::CollectLogprobs(
                state.logits(), token, sampler.config().logprobs, vocab_size_)};
  }
  void Advance(TextRunnerState& base, TextRunnerToken token) const override {
    auto& state = base.As<State>();
    auto& session = state.session();
    if (session.position() != state.CheckpointPosition())
      throw std::logic_error(
          "Mistral 5: the session is not at the request's frontier");
    if (state.CheckpointPosition() >= max_context_)
      throw std::length_error("Mistral 5: context exhausted");
    const TextRunnerToken one[]{token};
    std::vector<float> logits(vocab_size_);
    state.logits().clear();
    session.Forward(Ids(one), {.logits = logits.data()});
    state.logits() = std::move(logits);
    state.set_position(state.CheckpointPosition() + 1);
  }

  /// One decode row per session in one pass.
  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    std::vector<rt::Session::BatchRows> lanes;
    std::vector<std::int32_t> tokens(advances.size());
    std::vector<std::vector<float>> logits(advances.size());
    RunAdvanceBatch(
        advances,
        [&](std::size_t i, const TextRunnerAdvance& lane) {
          auto& state = lane.state.get().As<State>();
          auto& session = state.session();
          if (session.position() != state.CheckpointPosition())
            throw std::logic_error(
                "Mistral 5: the session is not at the request's frontier");
          if (state.CheckpointPosition() >= max_context_)
            throw std::length_error("Mistral 5: context exhausted");
          const TextRunnerToken one[]{lane.token};
          tokens[i] = Ids(one).front();
          state.logits().clear();
          logits[i].resize(vocab_size_);
          lanes.push_back({&session, std::span(&tokens[i], 1), logits[i]});
        },
        [&] { rt::Session::ForwardBatch(lanes); },
        [&](std::size_t, const TextRunnerAdvance& lane) {
          auto& state = lane.state.get().As<State>();
          const auto i = static_cast<std::size_t>(&lane - advances.data());
          state.logits() = std::move(logits[i]);
          state.set_position(state.CheckpointPosition() + 1);
        });
  }

  /// One MTP cycle per lane on its working sampler, every lane's target
  /// rows in one pass, its draws published to the request's sampler.
  void Verify(std::span<const TextRunnerDecode> decodes,
              std::span<sampling::SamplerState> working,
              std::span<TextDecodeStep> steps) const override {
    using Task = m5::MtpCycleTask<rt::Session>;
    std::vector<Task> tasks;
    std::vector<std::size_t> lane_of;
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      try {
        tasks.push_back(Prepare(decodes[i], working[i]));
        lane_of.push_back(i);
      } catch (...) {
        steps[i] = {};
        steps[i].failure = std::current_exception();
      }
    }
    m5::RunMtpCycles<rt::Session>(
        std::span<Task>(tasks),
        [](std::span<const m5::MtpPassRows<rt::Session>> rows) {
          std::vector<rt::Session::BatchRows> lanes;
          for (const auto& r : rows)
            lanes.push_back({r.target, r.tokens, r.logits, r.verify});
          rt::Session::ForwardBatch(lanes);
        });
    for (std::size_t t = 0; t < tasks.size(); ++t) {
      const auto i = lane_of[t];
      steps[i] = {};
      if (tasks[t].failure) {
        steps[i].failure = tasks[t].failure;
        continue;
      }
      steps[i] = Step(decodes[i], tasks[t].result);
      decodes[i].sampler.get().CopyDrawStateFrom(working[i]);
      if (tasks.size() > 1)
        steps[i].execution_plan = {.kind = TextExecutionPlanKind::kBatched,
                                   .physical_width = tasks.size()};
    }
  }

private:
  TextPreparedPrompt Render(const ChatRequest& request, bool prepare,
                            const std::function<bool()>& cancelled) const {
    const bool images = std::ranges::any_of(
        request.messages,
        [](const auto& message) { return !message.images.empty(); });
    if (images && (request.raw_prompt || !image_cache_))
      throw std::invalid_argument(
          "Mistral 5: image input requires a vision encoder and chat framing");
    if (request.raw_prompt)
      return {.tokens = Tokenize(*request.raw_prompt),
              .context = {},
              .generated_prefix = {}};
    std::shared_ptr<m5::ImagePrompt> context;
    std::optional<m5::ImageRenderer> renderer;
    if (images) {
      if (prepare)
        context = std::make_shared<m5::ImagePrompt>();
      renderer.emplace(m5::ImageRenderer{
          *rt::ConfigOf(*model_).vision,
          prepare ? max_context_ : std::numeric_limits<std::size_t>::max(),
          context.get(), request.cache_prompt ? image_cache_.get() : nullptr,
          cancelled});
    }
    m5::ChatTemplate::Offsets offsets;
    auto ids =
        template_.Render(request, &offsets, renderer ? &*renderer : nullptr);
    if (images && prepare && ids.size() > max_context_)
      throw std::length_error("Mistral 5: visual prompt exceeds the context");
    std::shared_ptr<const std::vector<sampling::TokenId>> prefix;
    if (prepare && request.continue_final_message)
      prefix = std::make_shared<const std::vector<sampling::TokenId>>(
          ids.begin() + offsets.continuation, ids.end());
    return {.tokens = std::move(ids),
            .context = std::move(context),
            .system_prefix_tokens = offsets.system,
            .generated_prefix = std::move(prefix)};
  }

  [[nodiscard]] std::string_view StateAbi() const {
    return draft_tokens_ ? kMtpStateAbi : kStateAbi;
  }
  /// A lane's cycle: its session at the request's frontier, its width
  /// history, frontier logits and working sampler.
  m5::MtpCycleTask<rt::Session> Prepare(const TextRunnerDecode& decode,
                                        sampling::SamplerState& sampler) const {
    auto& state = decode.state.get().As<State>();
    if (!state.chain)
      throw std::logic_error("Mistral 5: MTP decode without a prompt");
    auto& session = state.session();
    if (session.position() != state.CheckpointPosition())
      throw std::logic_error(
          "Mistral 5: the session is not at the request's frontier");
    if (decode.max_tokens == 0)
      throw std::invalid_argument(
          "text runner decode step budget must be at least one token");
    // A cycle that fails in or after its target pass resets the session:
    // the next step finds it off the request's frontier.
    return {&session,
            &*state.chain,
            &state.logits(),
            &sampler,
            {.max_tokens = decode.max_tokens,
             .eos = static_cast<std::int32_t>(template_.eos()),
             .stop_at_eos = state.stop_at_eos()},
            {},
            {}};
  }
  TextDecodeStep Step(const TextRunnerDecode& decode,
                      m5::MtpCycleResult& result) const {
    auto& state = decode.state.get().As<State>();
    state.set_position(state.session().position());
    TextDecodeStep step;
    for (std::size_t i = 0; i < result.tokens.size(); ++i) {
      const auto token = static_cast<TextRunnerToken>(result.tokens[i]);
      step.selections.push_back({.token = token,
                                 .piece = Decode(std::span(&token, 1)),
                                 .logprobs = std::move(result.logprobs[i])});
    }
    step.draft_rounds = result.drafts ? 1 : 0;
    step.draft_tokens = result.drafts;
    step.draft_accepted_tokens = result.accepted;
    step.stop = result.stop;
    step.terminal_logprobs = std::move(result.terminal_logprobs);
    return step;
  }
  static std::vector<std::int32_t> Ids(std::span<const TextRunnerToken> t) {
    std::vector<std::int32_t> out;
    out.reserve(t.size());
    for (const auto id : t) {
      if (id > static_cast<TextRunnerToken>(INT32_MAX))
        throw std::out_of_range("Mistral 5: token id outside the vocabulary");
      out.push_back(static_cast<std::int32_t>(id));
    }
    return out;
  }

  std::shared_ptr<const rt::DeviceModel> model_;
  std::unique_ptr<tokenization::TekkenTokenizer> tokenizer_;
  m5::ChatTemplate template_;
  std::unique_ptr<m5::ImageCache> image_cache_;
  std::uint32_t max_context_;
  std::string model_id_;
  std::uint32_t draft_tokens_;
  core::speculative::WidthMode width_mode_;
  /// Cycle costs and confidence calibration, learned across requests.
  std::unique_ptr<m5::MtpMeasures> measures_ =
      std::make_unique<m5::MtpMeasures>();
  std::vector<std::uint8_t> identity_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};

}  // namespace

bool Open(TextModelReader, const TextModelSpec& spec, LoadedTextModel& loaded,
          std::string* error) {
  const auto refuse = [&](std::string message) {
    SetError(error, "Mistral 5: " + std::move(message));
    return false;
  };
  const auto& speculative = spec.speculative_config;
  const bool mtp = speculative.backend == TextSpeculativeBackend::kMtp;
  if (speculative.backend != TextSpeculativeBackend::kDisabled && !mtp)
    return refuse("only MTP speculative decoding is supported");
  if (mtp && !speculative.draft_model_path.empty())
    return refuse(
        "the MTP module is part of the checkpoint; no draft model is taken");
  if (mtp &&
      (speculative.max_draft_tokens == 0 || speculative.min_draft_tokens != 1))
    return refuse(
        "MTP drafts a chain of 1..--draft-tokens; custom draft floors are "
        "unsupported");
  if (!spec.lora.empty() || !spec.default_lora.empty())
    return refuse("LoRA adapters are not supported");
  if (!spec.abliteration_profiles.empty())
    return refuse("abliteration profiles are not supported");
  if (!spec.vision_model_path.empty())
    return refuse(
        "the vision encoder is part of the checkpoint; no projector file is "
        "taken");
  if (spec.kv_pool_bytes)
    return refuse("a shared K/V block pool is not supported");
  if (!spec.model_options.empty())
    return refuse("this model takes no model options");
  try {
    const std::filesystem::path directory(spec.path);
    // Durable checkpoints are keyed by every file of the checkpoint (digests
    // cached by file identity); RAM checkpoints by the loaded model.
    std::string fingerprint;
    if (DiskCacheEnabled(spec.disk_cache_config)) {
      fingerprint = spec.disk_cache_config.model_artifact_fingerprint;
      if (fingerprint.empty())
        fingerprint = core::FileSetIdentityHex(
            directory, m5::NativeCheckpoint::Open(directory).Files());
    }
    auto tokenizer = std::make_unique<tokenization::TekkenTokenizer>(
        tokenization::TekkenTokenizer::FromFile(directory / m5::kTokenizer));
    rt::LoadOptions options;
    options.context =
        spec.benchmark ? spec.benchmark->Context(true) : spec.max_context;
    options.kvarn_bits = cli::SymmetricKvBits(spec.kv_cache_type);
    options.draft_tokens = mtp ? speculative.max_draft_tokens : 0;
    options.batch_sessions = static_cast<std::uint32_t>(
        std::max<std::size_t>(spec.session_count, 1));
    auto model = rt::LoadDeviceModel(directory, options);
    // Best effort: a failed warm-up leaves the code objects to the first
    // request, which reports any real device failure itself.
    const auto warm_start = std::chrono::steady_clock::now();
    const auto warm_ms = [&] {
      return std::to_string(std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - warm_start)
                                .count());
    };
    try {
      rt::WarmUp(model);
      Logger::Info("loader", "event=warmup ms=" + warm_ms() + " " +
                                 Logger::MemoryStatus());
    } catch (const std::exception& e) {
      Logger::Warn("loader", "event=warmup status=failed ms=" + warm_ms() +
                                 " reason=" + e.what());
    }
    const auto context = rt::ContextOf(*model);
    loaded.supports_images = rt::VisionOf(*model) != nullptr;
    loaded.supports_videos = false;
    loaded.runner = std::make_shared<Runner>(
        std::move(model), std::move(tokenizer), context, "mistral5",
        options.draft_tokens, speculative.width_mode, fingerprint);
    if (spec.benchmark) {
      const auto checkpoint = m5::NativeCheckpoint::Open(directory);
      std::uintmax_t bytes = 0;
      for (const auto& file : checkpoint.Files())
        bytes += std::filesystem::file_size(directory / file);
      loaded.benchmark = [runner = loaded.runner, workload = *spec.benchmark,
                          bytes] {
        return bench::RunText(
            *runner, workload,
            [](TextRunnerState& base) -> std::span<const float> {
              auto& state = base.As<State>();
              // The last verification can leave its recurrent commit queued.
              const auto status =
                  hipStreamSynchronize(state.session().stream());
              if (status != hipSuccess)
                throw std::runtime_error(hipGetErrorString(status));
              return state.logits();
            },
            bytes / 1073741824.0, "ROCm (HIP)");
      };
    }
    return true;
  } catch (const std::exception& e) {
    return refuse(e.what());
  }
}

}  // namespace gufo::server::mistral5_factory
