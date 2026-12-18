// The Mistral 5 text runner: Tekken tokenization, the tekken v15 chat
// framing and one device session per cache slot. Sessions run one request
// each, prefill in chunks of the load's chunk rows and decode one token per
// pass. The cache keeps no continuation (no components, no snapshots), and
// the runner states so in its descriptor.

#include <algorithm>
#include <stdexcept>

#include "src/cache/slot_adapter.hpp"
#include "src/core/json_constraint.hpp"
#include "src/core/text/hip_text_runner.hpp"
#include "src/core/text/model_load.hpp"
#include "src/models/mistral5/chat_template.hpp"
#include "src/models/mistral5/native_checkpoint.hpp"
#include "src/models/mistral5/runtime/executor.hpp"
#include "src/models/mistral5/text_entry.hpp"

namespace gufo::server::mistral5_factory {
namespace {

namespace m5 = models::mistral5;
namespace rt = models::mistral5::runtime;

constexpr std::string_view kStateAbi = "mistral5-rocm-session-v1";

/// One session's device state, owned by its cache slot.
class SessionSlot final : public cache::RestoreSlot {
public:
  SessionSlot(cache::MutationGuard& guard,
              std::shared_ptr<const rt::DeviceModel> model)
      : RestoreSlot(guard), stream_(CreateStream()), session(model, stream_) {}
  ~SessionSlot() override { hip::LogCleanupError(hipStreamDestroy(stream_)); }

private:
  static hipStream_t CreateStream() {
    hipStream_t s{};
    HIP_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    return s;
  }
  hipStream_t stream_;

public:
  rt::Session session;
};

/// Slots without continuation: no components to capture or restore. A
/// restore of an empty position list resets the session; anything else is
/// refused, since no component of this model is ever published.
class SessionAdapter final : public cache::SlotAdapterBase {
public:
  SessionAdapter(std::shared_ptr<const rt::DeviceModel> model,
                 cache::Identity identity, cache::Rows chunk)
      : SlotAdapterBase(std::move(identity)),
        model_(std::move(model)),
        chunk_(chunk) {}

  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {.continuation = false, .persistent_encoding = false};
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override {
    return std::make_unique<SessionSlot>(guard, model_);
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override {
    return {};
  }
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override {
    return cache::PrefillChunks(first, end, chunk_);
  }
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override {
    throw Refused();
  }
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&,
                                              cache::ComponentId, cache::Rows,
                                              cache::Rows, std::span<std::byte>,
                                              cache::Stream&) override {
    throw Refused();
  }
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows, cache::Rows,
                                             std::span<const std::byte>,
                                             cache::Stream&) override {
    throw Refused();
  }
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override {
    throw Refused();
  }

  static rt::Session& SessionOf(cache::Slot& slot) {
    return dynamic_cast<SessionSlot&>(slot).session;
  }

private:
  static std::logic_error Refused() {
    return std::logic_error(
        "Mistral 5 sessions keep no continuation components: capture, copy "
        "and restore of cached rows are not supported yet");
  }
  cache::RestoreSlot& StateOf(cache::Slot& slot) const override {
    return dynamic_cast<SessionSlot&>(slot);
  }
  void PrepareRestore(
      cache::RestoreSlot&,
      const std::vector<cache::ComponentPosition>& ordered) override {
    if (!ordered.empty())
      throw Refused();
  }
  bool CommitRestore(cache::RestoreSlot& slot) override {
    dynamic_cast<SessionSlot&>(slot).session.Reset();
    return true;
  }
  bool ResetSlot(cache::RestoreSlot& slot) override {
    dynamic_cast<SessionSlot&>(slot).session.Reset();
    return true;
  }

  std::shared_ptr<const rt::DeviceModel> model_;
  cache::Rows chunk_;
};

class State final : public PositionedTextRunnerState {
public:
  State(rt::Session& session, cache::Adapter& adapter, cache::Slot& slot)
      : session(session), adapter_(&adapter), slot_(&slot) {}
  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    logits.clear();
    position_ = 0;
  }
  rt::Session& session;
  /// The F32 logits of the last row run; empty before the prompt's end.
  std::vector<float> logits;

private:
  cache::Adapter* adapter_;
  cache::Slot* slot_;
};

class Runner final : public HipTextModelRunner {
public:
  Runner(std::shared_ptr<const rt::DeviceModel> model,
         std::unique_ptr<tokenization::TekkenTokenizer> tokenizer,
         std::uint32_t max_context, std::string model_id)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        template_(*tokenizer_),
        max_context_(max_context),
        model_id_(std::move(model_id)) {
    tool_format_ = m5::kToolFormat;
    vocab_size_ = rt::ConfigOf(*model_).vocab;
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {.model_id = model_id_,
            .state_abi = std::string(kStateAbi),
            .max_context = max_context_,
            .kv_cache_type = "f16",
            .kv_layout_version = 1,
            .capabilities =
                TextRunnerCapabilities{.incremental_prefill = true,
                                       .snapshot = false,
                                       .fork = false,
                                       .final_token_advance_required = false,
                                       .prefix_reuse = false}};
  }
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return HipSessionClaim(
        {.resident_weights_bytes = rt::ResidentBytes(*model_),
         .per_request_state_bytes = rt::Session::DeviceBytes(*model_)});
  }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger&) const override {
    return CreateHipComponentCacheResources(std::make_unique<SessionAdapter>(
        model_, cache::Identity(kStateAbi.begin(), kStateAbi.end()),
        model_chunk()));
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    return std::make_unique<State>(SessionAdapter::SessionOf(slot), adapter,
                                   slot);
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<std::uint32_t> ids;
    tokenizer_->Encode(text, &ids);
    return {ids.begin(), ids.end()};
  }
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    if (request.raw_prompt)
      return Tokenize(*request.raw_prompt);
    const auto ids = template_.Render(request);
    return std::vector<TextRunnerToken>(ids.begin(), ids.end());
  }
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    if (request.raw_prompt)
      return *request.raw_prompt;
    std::string text;
    tokenizer_->Decode(template_.Render(request), &text,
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
      std::span<const TextRunnerToken> tokens) const override {
    std::vector<std::uint32_t> ids(tokens.begin(), tokens.end());
    return template_.CountReasoningTokens(ids);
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
    // A prompt from its first token starts an empty session; any other
    // frontier must be where the session stands.
    if (offset == 0 && state.session.position() != 0)
      state.session.Reset();
    if (offset != state.CheckpointPosition() ||
        offset != state.session.position() || offset >= prompt.size() ||
        prompt.size() > max_context_)
      throw std::invalid_argument("Mistral 5: invalid prefill frontier");
    const auto count = std::min<std::size_t>(
        {budget, prompt.size() - offset, state.session.chunk_rows()});
    if (!count)
      throw std::invalid_argument("Mistral 5: empty prefill step");
    const auto ids = Ids(prompt.subspan(offset, count));
    const bool end = offset + count == prompt.size();
    std::vector<float> logits(end ? vocab_size_ : 0);
    state.logits.clear();
    state.session.Forward(ids, {.logits = end ? logits.data() : nullptr});
    state.logits = std::move(logits);
    state.set_position(offset + count);
    return {.consumed_tokens = count, .decode_ready = end};
  }
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& base, sampling::SamplerState& sampler) const override {
    auto& state = base.As<State>();
    if (state.logits.empty())
      throw std::logic_error("Mistral 5: no frontier logits to select from");
    const auto token = sampler.Sample(state.logits);
    return {.stop = token == template_.eos(),
            .token = token,
            .piece = Decode(std::span(&token, 1))};
  }
  void Advance(TextRunnerState& base, TextRunnerToken token) const override {
    auto& state = base.As<State>();
    if (state.session.position() != state.CheckpointPosition())
      throw std::logic_error(
          "Mistral 5: the session is not at the request's frontier");
    if (state.CheckpointPosition() >= max_context_)
      throw std::length_error("Mistral 5: context exhausted");
    const TextRunnerToken one[]{token};
    std::vector<float> logits(vocab_size_);
    state.logits.clear();
    state.session.Forward(Ids(one), {.logits = logits.data()});
    state.logits = std::move(logits);
    state.set_position(state.CheckpointPosition() + 1);
  }

private:
  [[nodiscard]] cache::Rows model_chunk() const {
    return rt::ChunkRowsOf(*model_);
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
  std::uint32_t max_context_;
  std::string model_id_;
};

}  // namespace

bool Open(TextModelReader, const TextModelSpec& spec, LoadedTextModel& loaded,
          std::string* error) {
  const auto refuse = [&](std::string message) {
    SetError(error, "Mistral 5: " + std::move(message));
    return false;
  };
  if (spec.speculative_config.backend != TextSpeculativeBackend::kDisabled)
    return refuse(
        "speculative decoding (MTP) is not available yet; serve without "
        "--speculative");
  if (!spec.lora.empty() || !spec.default_lora.empty())
    return refuse("LoRA adapters are not supported");
  if (!spec.abliteration_profiles.empty())
    return refuse("abliteration profiles are not supported");
  if (!spec.vision_model_path.empty())
    return refuse("image input is not supported");
  if (!spec.disk_cache_config.directory.empty())
    return refuse(
        "the disk cache needs continuation snapshots, which this "
        "model does not publish yet");
  if (spec.kv_cache_type && *spec.kv_cache_type != cli::KvCacheType::kFp16)
    return refuse("only FP16 K/V is supported");
  if (spec.kv_pool_bytes)
    return refuse("a shared K/V block pool is not supported");
  if (!spec.model_options.empty())
    return refuse("this model takes no model options");
  try {
    const std::filesystem::path directory(spec.path);
    auto tokenizer = std::make_unique<tokenization::TekkenTokenizer>(
        tokenization::TekkenTokenizer::FromFile(directory / m5::kTokenizer));
    rt::LoadOptions options;
    options.context = spec.max_context;
    auto model = rt::LoadDeviceModel(directory, options);
    const auto context = rt::ContextOf(*model);
    loaded.runner = std::make_shared<Runner>(
        std::move(model), std::move(tokenizer), context, "mistral5");
    return true;
  } catch (const std::exception& e) {
    return refuse(e.what());
  }
}

}  // namespace gufo::server::mistral5_factory
