#include "src/models/qwen4exp/engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <limits>
#include <optional>
#include <type_traits>

#include "src/cache/persistence_identity.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/speculative/verification_loop.hpp"
#include "src/core/text/capacities.hpp"
#include "src/families/qwen/dflash/executor.hpp"
#include "src/families/qwen/dflash/target_formats.hpp"
#include "src/families/qwen/native_pack.hpp"
#include "src/models/qwen4exp/adaptation.hpp"
#include "src/models/qwen4exp/continuation_hooks.hpp"
#include "src/models/qwen4exp/draft_vocab.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/kvarn_plane.hpp"
#include "src/models/qwen4exp/mtp_plan.hpp"
#include "src/models/qwen4exp/native_metadata.hpp"
#include "src/models/qwen4exp/native_weights.hpp"
#include "src/models/qwen4exp/ngram.hpp"
#include "src/models/qwen4exp/runtime/device_model.hpp"
#include "src/models/qwen4exp/runtime/executor.hpp"
#include "src/models/qwen4exp/weights.hpp"

namespace gufo::models::qwen4exp {
namespace {

// gfx1151, served repository prompts: 4096-token chunks prefill 24K-102K
// tokens 6-11% faster than 2048 (pp4096 +5% at d0, +6% at d32K). Each
// chunk's n-gram gather doubles; next-chunk prefetch overlaps that read.
// Prefill logits do not depend on the chunk size
// (pre-budget queries always take the dense attention tiles).
constexpr std::uint32_t kPrefillChunkTokens = 4096;
// A prompt pass with no session decoding beside it takes up to
// ModelOptions::wide_pass_rows rows when the device and the host have the
// memory (upstream #1265, #952: served prompts of 28K-85K tokens 2-7% faster
// than in 4096-row passes, and 116,803 tokens 1742 against 1590 tok/s in
// FN-B). Those passes run on a second set of the row buffers, mapped only
// while they run and freed before the next decode step or when the server
// goes idle, so loading costs no more memory than before. Passes beside
// decoders stay narrow: a decoder would wait for the whole wider pass. With
// the tail rows, the 14,336-row pass plus the indexer's top-k rows fills a
// 16,384-row ring; the 6,144-row lone pass of a multi-session server keeps
// the narrow 8,192-row ring.
// A prompt ending this close past a chunk finishes in that chunk: a separate
// tail pass costs about as much as this many more chunk rows.
constexpr std::uint32_t kPrefillTailTokens = 128;
static_assert((kWidePassRows - kPrefillTailTokens) % 128 == 0 &&
              (kLoneWidePassRows - kPrefillTailTokens) % 128 == 0 &&
              kPrefillChunkTokens % 128 == 0);

/// MemAvailable less CmaFree from /proc/meminfo: free CMA pages hold only
/// movable pages, never GPU memory. Without the file, the platform's
/// available figure.
std::uint64_t MeminfoAvailableBytes() {
  std::ifstream meminfo("/proc/meminfo");
  std::optional<std::uint64_t> available;
  std::uint64_t cma_free = 0;
  std::string key;
  std::uint64_t kib = 0;
  std::string unit;
  while (meminfo >> key >> kib) {
    std::getline(meminfo, unit);
    if (key == "MemAvailable:")
      available = kib * 1024;
    else if (key == "CmaFree:")
      cma_free = kib * 1024;
  }
  if (!available)
    return platform::AvailableMemoryBytes();
  return *available > cma_free ? *available - cma_free : 0;
}

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

constexpr std::array<char, 8> kSessionSnapshotMagic{'Q', 'F', 'N', 'S',
                                                    'E', 'S', 'S', '1'};

/// Host-side session fields ahead of the executor payload: the token
/// history and the logits of the last token.
struct SessionSnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t version;
  std::uint32_t vocab_size;
  std::uint32_t token_count;
  std::uint32_t hidden_rows;
  std::uint64_t executor_bytes;
  MtpLengthState draft_policy;
  std::uint32_t image_identity_bytes;
  std::uint32_t policy_concurrency;
  std::uint32_t reserved{0};
  speculative::PromptLookup<>::State lookup;
};
static_assert(std::is_trivially_copyable_v<SessionSnapshotHeader>);

std::uint64_t SessionSnapshotHostBytes(std::uint32_t token_count,
                                       std::uint32_t vocab_size,
                                       std::size_t image_bytes) {
  return sizeof(SessionSnapshotHeader) + image_bytes +
         std::uint64_t{token_count} * sizeof(std::int32_t) +
         std::uint64_t{vocab_size} * sizeof(float);
}

// Brackets one public execution with the continuation hooks. AfterExecution
// also runs when the execution fails or throws: it only marks the device
// work submitted so far.
class ExecutionScope {
public:
  explicit ExecutionScope(ContinuationHooks* hooks) : hooks_(hooks) {
    if (hooks_)
      hooks_->BeforeExecution();
  }
  ~ExecutionScope() {
    if (hooks_)
      hooks_->AfterExecution();
  }
  ExecutionScope(const ExecutionScope&) = delete;
  ExecutionScope& operator=(const ExecutionScope&) = delete;

private:
  ContinuationHooks* hooks_;
};

/// sampling::CollectLogprobs of `rows` consecutive `vocab`-wide rows of
/// `raw`, row i selecting target(i) with `count` alternatives. Each row runs
/// the same serial full-vocabulary reduction wherever it runs, so the values
/// stay bit-identical. Running the rows concurrently keeps a long chain from
/// holding the executor once per row. A fixed number of workers takes
/// interleaved rows: a 63-row wide chain with one thread per row added 62
/// threads and about 95 MiB of RSS. A non-finite row throws.
template<class Target>
std::vector<std::optional<sampling::TokenLogprobs>> CollectRowLogprobs(
    std::span<const float> raw, std::size_t vocab, std::uint32_t rows,
    const Target& target, std::optional<std::uint32_t> count,
    std::size_t generation_vocab) {
  constexpr std::uint32_t kLogprobWorkers = 8;
  std::vector<std::optional<sampling::TokenLogprobs>> values(rows);
  const auto workers = std::min(rows, kLogprobWorkers);
  const auto work = [&](std::uint32_t first) {
    for (auto i = first; i < rows; i += workers)
      values[i] = sampling::CollectLogprobs(
          raw.subspan(std::size_t{i} * vocab, vocab),
          static_cast<sampling::TokenId>(target(i)), count, generation_vocab);
  };
  std::vector<std::future<void>> others;
  others.reserve(workers ? workers - 1 : 0);
  for (std::uint32_t w = 1; w < workers; ++w)
    others.push_back(
        std::async(std::launch::async | std::launch::deferred, work, w));
  // If a row throws, the remaining futures join as they are destroyed.
  if (workers)
    work(0);
  for (auto& other : others)
    other.get();
  return values;
}

/// Appends rows the device scored (Executor::ForwardScoreRows/ScorePack) for
/// `targets`, refusing a non-finite row as sampling::CollectLogprobs does.
void AppendScored(std::span<const rocm::ScoredLogprob> rows,
                  std::span<const std::int32_t> targets,
                  std::vector<sampling::TokenLogprobs>* scored) {
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (rows[i].nonfinite != 0)
      throw std::runtime_error("non-finite target logits");
    scored->push_back({.selected = {static_cast<sampling::TokenId>(targets[i]),
                                    rows[i].logprob}});
  }
}

}  // namespace

Model::~Model() = default;

bool Model::IsNativeExl3() const noexcept {
  return reader_ &&
         reader_->GetMetadataBool(quant::exl3::kNativeKey).value_or(false);
}

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  std::shared_ptr<Model> m(new Model());
  if (!SupportedKvarnBits(options.kvarn_bits)) {
    if (error_msg)
      *error_msg = "KVarN bits must be 4, 6 or 8";
    return nullptr;
  }
  if (options.decode_concurrency == 0 ||
      options.decode_concurrency > rocm::kBatchSessions) {
    AssignError(error_msg, "decode concurrency must be between one and eight");
    return nullptr;
  }
  if (options.max_draft_tokens == 0) {
    AssignError(error_msg, "draft token limit must be positive");
    return nullptr;
  }
  if (!options.dflash_model_path.empty() && !options.mtp_model_path.empty()) {
    AssignError(error_msg, "load either an MTP or a DFlash-2 drafter");
    return nullptr;
  }
  m->options_ = options;
  m->reader_ = OpenArtifactMetadata(model_path, error_msg);
  if (!m->reader_) {
    return nullptr;
  }
  const bool exl3 =
      m->reader_->FindMetadata(quant::exl3::kCheckpointKey) != nullptr;
  if (const auto unavailable = HcModeUnavailable(options.hc_mode, exl3);
      !unavailable.empty()) {
    AssignError(error_msg, std::string(unavailable));
    return nullptr;
  }
  auto weights =
      exl3 ? LoadExl3Model(model_path, *m->reader_, options.hc_mode, error_msg)
           : ModelWeights::Bind(*m->reader_, error_msg);
  if (!weights) {
    return nullptr;
  }
  weights->hc_mode = options.hc_mode;
  m->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  if (options.rope_scaling.has_value()) {
    if (!ValidateRopeScaling(*options.rope_scaling,
                             m->weights_->config.context_length, error_msg)) {
      return nullptr;
    }
    m->weights_->config.rope_scaling = *options.rope_scaling;
  }
  const Config& c = m->weights_->config;
  m->cycle_costs_.emplace(
      MtpCostTableFor({c.num_layers, c.hidden_size, c.num_experts,
                       c.num_experts_used, c.expert_ff}));
  m->batch_policy_.emplace(*m->cycle_costs_, options.width_mode);
  if (options.max_context == 0 || options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "context exceeds the model's " +
                               std::to_string(c.MaxContextLength()) +
                               " tokens");
    return nullptr;
  }
  try {
    m->vision_ = qwen::vision::Encoder::Open(
        model_path, options.vision_model_path, c.hidden_size);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return nullptr;
  }
  m->tokenizer_ =
      tokenization::QwenTokenizer::CreateFromGguf(*m->reader_, error_msg);
  if (!m->tokenizer_) {
    return nullptr;
  }
  if (c.ple_layer >= 0) {
    m->ngram_ = NgramTable::ForModel(model_path, *m->reader_, *m->weights_,
                                     options.ngram_table_path, error_msg);
    if (!m->ngram_) {
      return nullptr;
    }
  }
  if (!options.mtp_model_path.empty()) {
    m->mtp_reader_ = OpenArtifactMetadata(options.mtp_model_path, error_msg);
    if (!m->mtp_reader_) {
      return nullptr;
    }
    const bool mtp_exl3 =
        m->mtp_reader_->FindMetadata(quant::exl3::kCheckpointKey) != nullptr;
    if (mtp_exl3 != exl3) {
      AssignError(error_msg, "trunk and MTP weight formats must match");
      return nullptr;
    }
    auto mtp = mtp_exl3 ? LoadExl3Mtp(options.mtp_model_path, *m->mtp_reader_,
                                      *m->weights_, error_msg)
                        : MtpWeights::Bind(*m->mtp_reader_, c, error_msg);
    if (!mtp) {
      return nullptr;
    }
    m->mtp_weights_ = std::make_unique<MtpWeights>(std::move(*mtp));
  }
  m->device_ = rocm::DeviceModel::Upload(*m->weights_, *m->reader_,
                                         m->mtp_weights_.get(),
                                         m->mtp_reader_.get(), error_msg);
  if (!m->device_) {
    return nullptr;
  }
  if (m->mtp_weights_ && options.mtp_vocab == MtpVocabMode::kFull) {
    // Pack complete physical rows for the existing projection operator.
    // Candidate selection still stops at the logical generation vocabulary.
    if (!m->device_->SetDraftVocab(m->device_->output().rows, {}, error_msg))
      return nullptr;
  } else if (m->mtp_weights_ &&
             BindMtpDraftSubset(options.mtp_vocab, c.GenerationVocabSize())) {
    std::vector<std::int32_t> specials;
    for (std::uint32_t id = kMtpDraftVocab; id < c.GenerationVocabSize(); ++id)
      if (m->tokenizer_->IsSpecialToken(id))
        specials.push_back(static_cast<std::int32_t>(id));
    // A vocabulary with more special tokens than table rows drafts over the
    // full head.
    if (specials.size() < kMtpDraftExtraRows) {
      m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
      if (!m->device_->SetDraftVocab(kMtpDraftVocab, std::move(specials),
                                     error_msg))
        return nullptr;
      m->draft_subset_ = true;
    }
  }
  if (!options.dflash_model_path.empty() &&
      !m->LoadDFlash(options.dflash_model_path, error_msg))
    return nullptr;
  rocm::Executor::Options exec;
  exec.max_batch = m->PrefillThroughCapacity();
  exec.decode_concurrency = options.decode_concurrency;
  exec.wide_batch = std::min(options.wide_pass_rows, options.max_context);
  // Reserve one target logit row for the anchor and one for each proposal.
  const auto drafts =
      m->mtp_weights_ || m->dflash_ ? options.max_draft_tokens : 0U;
  if (drafts >= exec.max_batch) {
    AssignError(error_msg, "draft block exceeds target verification workspace");
    return nullptr;
  }
  exec.max_logit_rows = drafts + 1;
  if (m->dflash_) {
    const auto& draft = m->dflash_->GetDFlashConfig();
    exec.dflash_layers = draft.target_layer_ids;
    exec.dflash_hc_mean = options.dflash_hc_mean;
    // A drafter attends one window; a batch pass needs all of its rows.
    exec.dflash_rows =
        std::max(std::min(options.max_context, draft.sliding_window),
                 rocm::kBatchSessions * rocm::kDecodeRows);
  }
  exec.max_speculative = exec.max_logit_rows;
  exec.max_context = options.max_context;
  exec.kvarn = options.kvarn;
  exec.kvarn_bits = options.kvarn_bits;
  exec.recurrent_state = options.recurrent_state;
  m->executor_ =
      rocm::Executor::Create(*m->device_, m->ngram_.get(), exec, error_msg);
  if (!m->executor_) {
    return nullptr;
  }
  try {
    const auto& c = m->config();
    // The full-content identity hashes every shard on a fresh digest cache
    // (about 45 s for the 111 GB UD-Q4_K_XL from a cold disk). Only loaded
    // profiles and runtime profile updates need it; computing it here warms
    // the digest cache so the first update does not hash under its lock.
    // Collection (`--collect-dir`) computes it itself.
    const bool needs_identity =
        !options.abliteration_profiles.empty() || options.abliteration_updates;
    const std::string identity =
        needs_identity ? m->ArtifactIdentity() : std::string{};
    auto profiles = LoadAbliterationProfiles(
        options.abliteration_profiles, c.hidden_size, c.num_layers, identity);
    if (options.abliteration_updates) {
      const std::size_t largest =
          std::size_t{2} * c.num_layers * adapt::kAbliterationMaxDirections;
      const std::size_t rows = 2 * adapt::kAbliterationMaxProfiles * largest;
      if (!m->executor_->ReserveAbliteration(rows, true, true, error_msg))
        return nullptr;
      m->ReplaceAbliteration(profiles);
    } else if (!profiles.empty()) {
      // Exactly the loaded profiles' rows.
      std::size_t rows = 0;
      bool triggers = false;
      for (const auto& profile : profiles) {
        rows += profile->direction_rows();
        triggers = triggers || profile->trigger.has_value();
      }
      if (!m->executor_->ReserveAbliteration(rows, profiles.size() > 1,
                                             triggers, error_msg))
        return nullptr;
      m->ReplaceAbliteration(profiles);
    }
    if (!options.lora.empty()) {
      m->loras_ = std::make_shared<const adapt::LoraRegistry>(
          options.lora, AdaptationSchemaFor(c, exl3));
      if (!m->executor_->UploadLoras(m->loras_, error_msg))
        return nullptr;
    }
    qwen::ValidateNativeSources(*m->reader_);
    if (m->mtp_reader_)
      qwen::ValidateNativeSources(*m->mtp_reader_);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return nullptr;
  }
  return m;
}

std::unique_ptr<Session> Model::CreateSession(
    core::SessionMode mode, std::uint32_t max_context, std::string* error_msg,
    std::shared_ptr<hip::KvBlockPool> pool) {
  if (max_context == 0 || max_context > options_.max_context) {
    AssignError(error_msg, "session context is outside the model limits");
    return nullptr;
  }
  sessions_created_.store(true, std::memory_order_relaxed);
  auto native =
      executor_->CreateSession(mode, max_context, error_msg, std::move(pool));
  if (!native) {
    return nullptr;
  }
  std::unique_ptr<hip::QwenDFlashGpuExecutor> dflash;
  if (dflash_ && mode == core::SessionMode::kSpeculative) {
    // On the target's stream: injections follow the passes that computed
    // their taps, and blocks precede the verification that reads them.
    dflash = hip::QwenDFlashGpuExecutor::Create(dflash_, max_context, error_msg,
                                                executor_->stream());
    if (!dflash)
      return nullptr;
    if (loras_) {
      // The drafter scores with this model's head: a session's head LoRA
      // applies to its proposals too (on the same stream).
      dflash->SetHeadDelta(
          [executor = executor_.get(), target = native.get()](
              const float* x, float* logits, std::uint32_t rows,
              hipStream_t stream) {
            std::string error;
            if (stream != executor->stream() ||
                !executor->AddHeadLora(*target, x, logits, rows, &error))
              throw std::runtime_error(
                  error.empty() ? "DFlash-2 head delta on another stream"
                                : error);
          },
          [target = native.get()] { return target->HasHeadTerms(); });
    }
  }
  if (vision_) {
    // Image-capable slots can first serve text. Prepare the stable RoPE
    // descriptor before any graphs capture a null pointer: replacing it
    // later destroys those graphs during image admission (5–12 ms here).
    try {
      native->PrepareVision(executor_->stream());
    } catch (const std::exception& exception) {
      AssignError(error_msg, exception.what());
      return nullptr;
    }
  }
  std::unique_ptr<Session> session(
      new Session(shared_from_this(), std::move(native)));
  if (dflash) {
    session->dflash_ = std::move(dflash);
    session->dflash_length_.emplace(options_.width_mode,
                                    options_.max_draft_tokens);
  }
  return session;
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text) const {
  std::vector<std::int32_t> out;
  for (auto id : tokenizer_->Encode(text)) {
    out.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
  return tokenizer_->Decode(ids);
}

std::string Model::TokenText(std::int32_t token) const {
  return tokenizer_->DecodeTokenCopy(static_cast<tokenization::TokenId>(token));
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  return tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token));
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::uint32_t Model::PrefillCapacity() const noexcept {
  return std::min(kPrefillChunkTokens, options_.max_context);
}

std::uint32_t Model::PrefillThroughCapacity() const noexcept {
  return std::min(kPrefillChunkTokens + kPrefillTailTokens,
                  options_.max_context);
}

std::size_t Model::StepThrough(std::size_t remaining,
                               std::size_t budget) const {
  const std::size_t narrow = PrefillThroughCapacity();
  const bool wide =
      budget > narrow && remaining > narrow && AcquireWidePasses();
  return wide ? std::size_t{executor_->pass_rows()} : narrow;
}

std::size_t Model::StepCapacity(std::size_t remaining,
                                std::size_t budget) const {
  const std::size_t through = StepThrough(remaining, budget);
  if (remaining <= through)
    return through;
  return through > PrefillThroughCapacity() ? through - kPrefillTailTokens
                                            : PrefillCapacity();
}

std::size_t Model::PlannedThrough() const noexcept {
  return options_.plan_wide_passes
             ? std::max(executor_->max_batch(), executor_->wide_batch())
             : executor_->max_batch();
}

std::size_t Model::PlannedChunk() const noexcept {
  const std::size_t through = PlannedThrough();
  return through > PrefillThroughCapacity() ? through - kPrefillTailTokens
                                            : PrefillCapacity();
}

std::size_t Model::PassThrough() const noexcept {
  return executor_->pass_rows();
}

std::size_t Model::PassChunk() const noexcept {
  const std::size_t through = PassThrough();
  return through > PrefillThroughCapacity() ? through - kPrefillTailTokens
                                            : PrefillCapacity();
}

bool Model::AcquireWidePasses() const {
  auto& status = wide_status_;
  status.rows = executor_->wide_batch();
  if (executor_->WidePassesMapped()) {
    status.mapped_now = false;
    return true;
  }
  const auto decision = executor_->AcquireWidePasses(
      host_available_ ? host_available_() : MeminfoAvailableBytes());
  status.bytes = decision.bytes;
  status.refused = decision.refused;
  status.mapped_now = decision.mapped && !decision.was_mapped;
  status.map_ms = decision.map_ms;
  status.device_free = decision.device_free;
  status.host_available = decision.host_available;
  if (status.mapped_now)
    ++status.maps;
  else if (!decision.mapped)
    ++status.refusals;
  return decision.mapped;
}

std::size_t Model::ReleaseWidePasses() const {
  if (!executor_->WidePassesMapped())
    return 0;
  const auto started = std::chrono::steady_clock::now();
  const std::size_t bytes = executor_->ReleaseWidePasses();
  if (bytes != 0) {
    wide_status_.unmap_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - started)
                                .count();
    ++wide_status_.releases;
  }
  return bytes;
}

Model::WideStatus Model::WidePassStatus() const {
  auto status = wide_status_;
  status.rows = executor_->wide_batch();
  status.bytes = executor_->WidePassBytes();
  if (status.rows == 0)
    status.refused = executor_->wide_unavailable();
  return status;
}

void Model::SetHostAvailableSampler(std::function<std::uint64_t()> sampler) {
  host_available_ = std::move(sampler);
}

std::string Model::DecodeOverlapSummary() const {
  const auto d = executor_->decode_overlap_calibration();
  if (!d.measured)
    return "measured=0 overlap=0 prefetch=" + std::to_string(int{d.prefetch});
  char times[96];
  std::snprintf(times, sizeof(times), " serial_ms=%.3f overlap_ms=%.3f",
                d.serial_ms, d.overlap_ms);
  return "measured=1 overlap=" + std::to_string(int{d.overlap}) +
         " prefetch=" + std::to_string(int{d.prefetch}) + times;
}

std::uint32_t Model::PrefillCheckpointTail() const noexcept {
  return executor_->PrefillCheckpointTail();
}

bool Model::HasMtp() const noexcept {
  return device_->has_mtp();
}

bool Model::HasFullDraftCopy() const noexcept {
  return device_->has_full_draft_copy();
}

bool Model::LoadDFlash(const std::string& path, std::string* error_msg) {
  // The drafter embeds its block and scores its proposals through the
  // target's own device tensors. Its shared kernels read these formats.
  const auto& embedding = device_->token_embd();
  const auto& head = device_->output();
  const Config& c = config();
  hip::DFlashTargetBinding target{
      .token_embedding =
          qwen::BorrowDraftTensor(embedding, qwen::DraftRows::kEmbedding),
      .output = qwen::BorrowDraftTensor(head, qwen::DraftRows::kOutput),
      .hidden_size = c.hidden_size,
      .vocab_size = c.vocab_size,
      .generation_vocab_size = c.GenerationVocabSize(),
      .num_layers = c.num_layers,
      .extended_context =
          options_.rope_scaling && options_.max_context > c.context_length
              ? options_.max_context
              : 0U,
  };
  if (target.token_embedding.empty() || target.output.empty()) {
    AssignError(error_msg,
                "DFlash-2 cannot read this target embedding or head");
    return false;
  }
  if (embedding.cols != c.hidden_size || head.cols != c.hidden_size ||
      embedding.rows != c.vocab_size || head.rows != c.vocab_size) {
    AssignError(error_msg, "DFlash-2 target tensors have unexpected shapes");
    return false;
  }
  dflash_ = hip::QwenDFlashGpuModel::Create(path, std::move(target), error_msg);
  if (!dflash_)
    return false;
  if (!dflash_->SupportsContext(options_.max_context)) {
    AssignError(error_msg,
                "context exceeds the DFlash-2 window's supported range");
    return false;
  }
  if (!dflash_->SupportsProposal(options_.max_draft_tokens)) {
    AssignError(error_msg, "DFlash capacity exceeds the draft block");
    dflash_.reset();
    return false;
  }
  return true;
}

std::uint64_t Model::MixedKvOnlyCohorts() const noexcept {
  return executor_->MixedKvOnlyCohorts();
}

bool Model::InDraftSubset(std::int32_t token) const {
  return token >= 0 && (static_cast<std::uint32_t>(token) < kMtpDraftVocab ||
                        tokenizer_->IsSpecialToken(
                            static_cast<tokenization::TokenId>(token)));
}

std::string Model::ModelName() const {
  if (const auto name = reader_->GetMetadataString("general.name");
      name && !name->empty())
    return std::string(*name);
  const auto regions = reader_->GetMappedRegions();
  if (!regions.empty() && !regions.front().source_path.empty())
    return regions.front().source_path.stem().string();
  return "qwen4exp";
}

const Config& Model::config() const noexcept {
  return weights_->config;
}

hip::KvBlockGeometry Model::KvGeometry(core::SessionMode mode,
                                       std::uint32_t context) const {
  return executor_->KvGeometry(mode, context);
}

std::size_t Model::ResidentBytes() const noexcept {
  // The drafter's packed weights and the executor's tap buffer (one row
  // per tap layer and hidden lane) are resident with the model.
  core::WeightBudget weights{device_->resident_bytes()};
  weights.Add(executor_->LoraWeightBytes());
  if (vision_)
    weights.Add(vision_->ResidentBytes());
  if (dflash_) {
    weights.Add(dflash_->GetPackedWeightBytes());
    weights.Add(executor_->DFlashTapBytes());
  }
  return weights.bytes;
}

std::size_t Model::SessionBytes(core::SessionMode mode,
                                std::uint32_t context) const noexcept {
  const std::size_t vision =
      vision_ ? std::size_t{context} * (config().hidden_size * sizeof(float) +
                                        3 * sizeof(std::int32_t)) +
                    64
              : 0;
  return BaseSessionBytes(mode, context) + vision;
}

std::size_t Model::BaseSessionBytes(core::SessionMode mode,
                                    std::uint32_t context) const noexcept {
  // Request-specific images are budgeted from their prepared dimensions by
  // the serving runner, not as max_context image tokens for every slot.
  std::size_t draft = 0;
  if (dflash_ && mode == core::SessionMode::kSpeculative) {
    try {
      // Any slot can coordinate a typed DecodeBatch up to the executor's
      // capacity, even when the server schedules fewer requests.
      const auto usage = hip::QwenDFlashGpuExecutor::EstimateMemoryUsage(
          *dflash_, context, rocm::kBatchSessions, options_.max_draft_tokens);
      draft = usage.request_state_bytes + usage.temporary_scratch_bytes;
    } catch (const std::exception&) {
      draft = 0;  // CreateSession reports the invalid context
    }
  }
  return executor_->SessionBytes(mode, context,
                                 mode == core::SessionMode::kSpeculative
                                     ? executor_->max_speculative() - 1
                                     : 0) +
         draft;
}

std::size_t Model::DeferredScratchBytes() const {
  return executor_->DeferredScratchBytes();
}

static_assert(Model::kWideCopyRows == rocm::Executor::kWideRows);

std::size_t Model::ReleaseDraftHeadCopy() noexcept {
  if (sessions_created_.load(std::memory_order_relaxed))
    return 0;
  return device_->ReleaseDraftHeadCopy();
}

void Model::LimitCopyRows(std::uint32_t rows) noexcept {
  executor_->LimitCopyRows(rows);
}

bool Model::ReserveDecodeScratch(std::string* error_msg) {
  return executor_->ReserveDecodeScratch(error_msg);
}

bool Model::WarmUp(std::string* error_msg) {
  // The kernels live in about twenty translation units, each its own fat
  // binary that HIP loads on its first launch. Load calibration launches
  // only the decode MoE ones, so the first request's prefill used to load
  // the rest (first ttft 144 ms against 114 ms upstream, whose single kernel
  // unit loads with the first launch at load; later prompts were faster).
  // A temporary session takes that, the GEMM tier's arena growth and the
  // first library plans here. It shares nothing with serving sessions:
  // those start from CreateSession's zeroed state as before.
  constexpr std::uint32_t kContext = 512;
  if (options_.max_context < 64)
    return true;
  const auto prompt = Tokenize(
      "Warm-up: the quick brown fox jumps over the lazy dog, then rests "
      "beside the river until evening.");
  if (prompt.size() < 2)
    return true;
  // The session, its graphs and rollback rows are gone when this returns, so
  // the draft head copy may still be released before the serving sessions
  // are created (declared first: restored after the session is destroyed).
  struct RestoreCreated {
    std::atomic<bool>& flag;
    bool value;
    ~RestoreCreated() { flag.store(value, std::memory_order_relaxed); }
  } restore{sessions_created_,
            sessions_created_.load(std::memory_order_relaxed)};
  auto session =
      CreateSession(HasMtp() ? core::SessionMode::kSpeculative
                             : core::SessionMode::kAutoregressive,
                    std::min(options_.max_context, kContext), error_msg);
  if (!session || !session->Sync(prompt, error_msg))
    return false;
  // Serving samples by default (temperature 0.7, top-k 20, top-p 0.8): one
  // decode step drafts, verifies and rolls back as a first request does. A
  // fixed seed keeps the warm-up itself reproducible.
  sampling::SamplingConfig sampling_config;
  sampling_config.temperature = 0.7F;
  sampling_config.top_k = 20;
  sampling_config.top_p = 0.8F;
  sampling_config.seed = 1;
  sampling::SamplerState sampler(sampling_config);
  Session::DecodeResult result;
  return session->DecodeStep(4, sampler, &result, error_msg, false);
}

std::size_t Session::AllocatedBytes() const noexcept {
  return session_->AllocatedBytes() +
         (dflash_ ? dflash_->GetMemoryUsage().TotalBytes() : 0);
}

Session::MemoryUsage Session::Memory() const noexcept {
  return {
      AllocatedBytes(), session_->RollbackBytes(), session_->VisionBytes(),
      session_->GraphCount(),
      (tokens_.capacity() + draft_added_.capacity()) * sizeof(std::int32_t) +
          (logits_.capacity() + verify_logits_.capacity()) * sizeof(float)};
}

NgramTotals Session::NgramRowTotals() const noexcept {
  return session_->NgramRowTotals();
}

bool Session::MtpEnabled() const noexcept {
  return session_->mtp_enabled();
}

Session::Session(std::shared_ptr<Model> model,
                 std::unique_ptr<rocm::Session> session)
    : model_(std::move(model)),
      session_(std::move(session)),
      draft_length_(model_->cycle_costs_->Table(),
                    model_->options_.max_draft_tokens,
                    model_->DecodeConcurrency(), model_->options_.width_mode),
      draft_vocab_(kMtpDraftExtraRows - model_->draft_specials_) {
  logits_.resize(model_->VocabSize());
}

bool Session::SyncDraftVocab(std::string* error_msg) {
  if (!model_->draft_subset_ || !MtpEnabled())
    return true;
  auto& exec = *model_->executor_;
  const auto first = model_->draft_specials_;
  if (draft_vocab_stale_ || draft_vocab_.scanned() > tokens_.size()) {
    if (!exec.ClearDraftRows(*session_, first, error_msg))
      return false;
    draft_vocab_.Reset();
    draft_vocab_stale_ = false;
  }
  const auto tabled = static_cast<std::uint32_t>(draft_vocab_.rare().size());
  draft_added_.clear();
  draft_vocab_.CatchUp(
      tokens_,
      [&](std::int32_t token) {
        return static_cast<std::uint32_t>(token) >=
                   model_->config().GenerationVocabSize() ||
               model_->InDraftSubset(token);
      },
      &draft_added_);
  return exec.AppendDraftRows(*session_, first + tabled, draft_added_,
                              error_msg);
}

Session::~Session() = default;

void Session::ResetDraftPolicy() {
  const ExecutionScope execution(continuation_hooks_);
  draft_length_.Reset();
  if (dflash_length_)
    dflash_length_->Reset();
  split_backoff_ = {};
  spare_wait_ = 0;
  // A fully reused prompt can start decoding without SyncImpl. It still
  // starts a new request: do not inherit a copy cursor or widen its first step.
  lookup_.BeginRequest();
  copy_window_ = {};
}

std::uint32_t Session::Position() const noexcept {
  return session_->position();
}
std::uint32_t Session::ContextSize() const noexcept {
  return session_->max_context();
}

void Session::Reset() {
  ResetImpl(false);
}

bool Session::ScratchReusable() const noexcept {
  // Only a valid session keeps its MTP scratch for the next request. Keeping
  // it after a stopped or cancelled request as well (0e0ebad8) left every
  // later short prefill about 7 ms (5 %) slower on gfx1151 and slowed
  // concurrent short replies 6-7 % (S3, docs/GFX1151-KNOWHOW.md). The
  // cancelled-peer stall it targeted did not recur without it (four FP16
  // runs and one KVarN K4V4 run, 2026-11-10).
  return IsValid();
}

void Session::ResetForReuse() {
  ResetImpl(ScratchReusable());
}

void Session::ResetImpl(bool reuse_mtp) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeReset();
  valid_ = false;
  session_->Reset(reuse_mtp);
  tokens_.clear();
  ForgetDraftContext();
  lookup_.Clear();
  hidden_base_ = 0;
  draft_length_.Reset();
  model_->executor_->MtpRewind(*session_, 0);
  if (continuation_hooks_)
    continuation_hooks_->AfterReset();
  valid_ = true;
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  session_->SetCancellationCheck(std::move(check));
}

std::string Model::ArtifactIdentity() const {
  return reader_->GetMetadataBool(quant::exl3::kNativeKey).value_or(false)
             ? qwen::NativeArtifactIdentity(*reader_)
             : core::GgufIdentityHex(*reader_);
}

AbliterationProfileSet Model::AbliterationProfiles() const {
  const auto table = executor_->Abliteration();
  return table ? table->profiles : AbliterationProfileSet{};
}

std::shared_ptr<const AbliterationTable> Model::Abliteration() const {
  return executor_->Abliteration();
}

std::shared_ptr<const AbliterationSettings> Model::ResolveAbliterationDefaults(
    std::span<const std::string> names) const {
  return qwen4exp::ResolveAbliterationDefaults(AbliterationProfiles(), names);
}

void Model::CheckAbliterationCombination(const AbliterationSettings& settings,
                                         const AbliterationTable* table) const {
  if (settings.parts.size() < 2)
    return;
  const auto current = table ? nullptr : executor_->Abliteration();
  if (!table)
    table = current.get();
  if (!table)
    throw std::invalid_argument("abliteration profile is not loaded");
  const auto plan =
      PlanAbliteration(adapt::AbliterationParts(settings), table->profiles);
  if (!executor_->UnionRowsAvailable(plan))
    throw std::invalid_argument(
        "abliteration: no free direction rows for this combination now "
        "(too many distinct combinations are active)");
}

std::shared_ptr<DynamicAbliteration> Model::StartDynamicAbliteration(
    std::shared_ptr<const AbliterationTable> table) {
  if (!table || table->candidates.empty())
    return nullptr;
  // The resolver holds the request's table: a profile replaced meanwhile
  // never changes what this request turns ON.
  const auto& candidates = table->candidates;
  return std::make_shared<DynamicAbliteration>(
      candidates, [table](std::span<const std::string> names) {
        return qwen4exp::ResolveAbliterationDefaults(table->profiles, names);
      });
}

void Model::ReplaceAbliteration(const AbliterationProfileSet& profiles) {
  auto candidates = PlanAbliterationTriggers(profiles);
  auto table = executor_->PrepareAbliteration(profiles);
  for (auto& candidate : candidates)
    for (std::size_t i = 0; i < table->profiles.size(); ++i)
      if (table->profiles[i]->name == candidate.profile)
        candidate.column = table->columns[i].value();
  table->candidates = std::move(candidates);
  executor_->PublishAbliteration(std::move(table));
}

void Session::SetActivationObserver(ActivationObserver observer,
                                    bool all_rows) {
  session_->SetActivationObserver(std::move(observer), all_rows);
}

void Session::ConfigureAbliteration(
    std::shared_ptr<const AbliterationSettings> settings,
    std::shared_ptr<const AbliterationTable> table) {
  const ExecutionScope execution(continuation_hooks_);
  const auto* active = session_->Abliteration();
  if (settings ? active && active->identity == settings->identity : !active)
    return;
  if (settings && !table)
    table = model_->executor_->Abliteration();
  if (settings)
    for (const auto* part : adapt::AbliterationParts(*settings))
      if (!table || !table->Find(part->profile))
        throw std::invalid_argument("abliteration profile is not loaded");
  if (!tokens_.empty())
    Reset();
  session_->ConfigureAbliteration(std::move(settings), std::move(table));
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt) {
  const ExecutionScope execution(continuation_hooks_);
  const auto identity = prompt ? prompt->IdentityForPrefix(tokens_.size())
                               : std::span<const std::uint8_t>{};
  if (!tokens_.empty() &&
      !std::ranges::equal(identity, ImageIdentity(tokens_.size())))
    Reset();
  const bool was_valid = valid_;
  valid_ = false;
  session_->ConfigureVision(prompt, model_->vision_,
                            model_->executor_->stream());
  image_prompt_ = std::move(prompt);
  valid_ = was_valid;
}

std::span<const std::uint8_t> Session::ImageIdentity(
    std::size_t token_count) const {
  return image_prompt_ ? image_prompt_->IdentityForPrefix(token_count)
                       : std::span<const std::uint8_t>{};
}

const AbliterationSettings* Session::ActiveAbliteration() const {
  return session_->Abliteration();
}

void Session::ConfigureLora(std::shared_ptr<const adapt::SessionLoras> loras) {
  const ExecutionScope execution(continuation_hooks_);
  if (loras && loras->empty())
    loras = nullptr;
  const auto* active = session_->Lora();
  if (loras ? active && active->identity == loras->identity : !active)
    return;
  if (!tokens_.empty())
    Reset();
  session_->ConfigureLora(loras);
}

std::shared_ptr<const adapt::SessionLoras> Model::AllLoras() const {
  if (!loras_)
    return nullptr;
  std::vector<adapt::LoraChoice> all;
  for (const auto& adapter : loras_->adapters())
    all.push_back({adapter.name, std::nullopt});
  return std::make_shared<const adapt::SessionLoras>(loras_->Select(all));
}

const adapt::SessionLoras* Session::ActiveLora() const {
  return session_->Lora();
}

void Session::ConfigureDynamicAbliteration(
    std::shared_ptr<DynamicAbliteration> state,
    std::shared_ptr<const AbliterationTable> table) {
  if (state && session_->Abliteration())
    throw std::logic_error(
        "dynamic abliteration starts on a session that is OFF");
  if (state && !table)
    table = model_->executor_->Abliteration();
  dynamic_table_ = state ? std::move(table) : nullptr;
  dynamic_ = std::move(state);
  session_->SetDetection(dynamic_ != nullptr);
}

void Session::ApplyDynamicAbliteration() {
  // A session left invalid by a failed operation is not decoded; its pass
  // records are not trusted.
  if (!valid_ || !dynamic_ || dynamic_->engaged())
    return;
  const auto committed = static_cast<std::uint32_t>(tokens_.size());
  dynamic_->Observe(session_->DetectorScores(), committed);
  auto settings = dynamic_->Engage(committed);
  if (!settings)
    return;
  // A1: the committed tokens keep their OFF state (no reset); every later
  // trunk pass projects. Detection stops: one profile at a time, sticky.
  session_->SetDetection(false);
  session_->ConfigureAbliteration(std::move(settings), dynamic_table_);
}

std::optional<DynamicAbliterationReport> Session::DynamicReport() {
  if (!dynamic_)
    return std::nullopt;
  if (!dynamic_->engaged())
    dynamic_->Observe(session_->DetectorScores(),
                      static_cast<std::uint32_t>(tokens_.size()));
  return dynamic_->Report();
}

std::vector<std::uint8_t> Session::ContinuationIdentity(
    std::size_t tokens) const {
  const auto image = ImageIdentity(tokens);
  // Up to a dynamic profile's switch point the tokens were computed OFF.
  const auto* settings = session_->AbliterationFor(tokens);
  auto identity = settings
                      ? AbliterationInputIdentity(image, *settings)
                      : std::vector<std::uint8_t>(image.begin(), image.end());
  if (const auto* lora = ActiveLora())
    return server::AdaptedInputIdentity(identity, {.lora = lora->identity});
  return identity;
}

std::uint32_t Session::KeptHiddenRows() const noexcept {
  return MtpEnabled()
             ? static_cast<std::uint32_t>(tokens_.size() - hidden_base_)
             : 0;
}

std::uint64_t Session::SnapshotBytes() const {
  if (!valid_)
    return 0;
  return SessionSnapshotHostBytes(static_cast<std::uint32_t>(tokens_.size()),
                                  model_->VocabSize(),
                                  ContinuationIdentity(tokens_.size()).size()) +
         model_->executor_->SnapshotBytes(*session_, KeptHiddenRows());
}

std::vector<std::pair<std::uint64_t, std::uint64_t>>
Session::SnapshotDraftRanges() const {
  if (!valid_)
    return {};
  const std::uint64_t host = SessionSnapshotHostBytes(
      static_cast<std::uint32_t>(tokens_.size()), model_->VocabSize(),
      ContinuationIdentity(tokens_.size()).size());
  auto ranges =
      model_->executor_->SnapshotDraftRanges(*session_, KeptHiddenRows());
  for (auto& range : ranges)
    range.first += host;
  return ranges;
}

std::uint64_t Session::PrefillCheckpointBytes(std::uint32_t position) const {
  if (!session_->VisionLayout().images.empty())
    return 0;
  const auto payload =
      model_->executor_->PrefillCheckpointBytes(*session_, position);
  return payload
             ? SessionSnapshotHostBytes(position, model_->VocabSize(),
                                        ContinuationIdentity(position).size()) +
                   payload
             : 0;
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg, SnapshotMode mode) const {
  if (!valid_ || tokens_.empty() || tokens_.size() != session_->position() ||
      tokens_.size() > std::numeric_limits<std::uint32_t>::max()) {
    AssignError(error_msg, "snapshot needs a synced, non-empty context");
    return nullptr;
  }
  if (!session_->CheckCancellation(error_msg))
    return nullptr;
  return SaveSnapshotImpl(*session_, tokens_, logits_, KeptHiddenRows(),
                          error_msg, mode);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshotImpl(
    const rocm::Session& state, std::span<const std::int32_t> tokens,
    std::span<const float> logits, std::uint32_t hidden_rows,
    std::string* error_msg, SnapshotMode mode) const {
  const auto token_count = static_cast<std::uint32_t>(tokens.size());
  const auto identity = ContinuationIdentity(token_count);
  const std::uint64_t executor_bytes =
      model_->executor_->SnapshotBytes(state, hidden_rows);
  const std::uint64_t host_bytes = SessionSnapshotHostBytes(
      token_count, model_->VocabSize(), identity.size());
  std::unique_ptr<SessionSnapshot> snapshot(
      new SessionSnapshot(host_bytes + executor_bytes));
  std::uint8_t* out = snapshot->data_.get();
  const SessionSnapshotHeader header{
      .magic = kSessionSnapshotMagic,
      .version =
          SnapshotPayloadVersion(model_->RecurrentState(), model_->Kvarn()),
      .vocab_size = model_->VocabSize(),
      .token_count = token_count,
      .hidden_rows = hidden_rows,
      .executor_bytes = executor_bytes,
      .draft_policy = draft_length_.State(),
      .image_identity_bytes = static_cast<std::uint32_t>(identity.size()),
      .policy_concurrency = model_->DecodeConcurrency(),
      .reserved = (state.AbliterationFor(token_count) ? 1u : 0u) |
                  (state.Lora() ? 2u : 0u),
      .lookup = lookup_.Save(),
  };
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  if (!identity.empty())
    std::memcpy(out, identity.data(), identity.size());
  out += identity.size();
  std::memcpy(out, tokens.data(), tokens.size_bytes());
  out += tokens.size_bytes();
  std::memcpy(out, logits.data(), logits.size_bytes());
  out += logits.size_bytes();
  if (!model_->executor_->SaveSnapshot(
          state, hidden_rows,
          std::span<std::uint8_t>(out,
                                  static_cast<std::size_t>(executor_bytes)),
          error_msg,
          mode == SnapshotMode::kBorrowed ? &snapshot->deferred_ : nullptr,
          snapshot->data_)) {
    return nullptr;
  }
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl({snapshot.data_.get(), snapshot.size_},
                             snapshot.deferred_.get(), error_msg);
}

bool Session::OwnsSnapshot(const SessionSnapshot& snapshot) const noexcept {
  return snapshot.deferred_ && session_->OwnsSnapshot(*snapshot.deferred_);
}

std::uint64_t SessionSnapshot::DeviceBytes() const {
  return deferred_ ? deferred_->DeviceBytes() : 0;
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> payload,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl(payload, nullptr, error_msg);
}

bool Session::RestoreSnapshotImpl(std::span<const std::uint8_t> payload,
                                  const rocm::SnapshotState* deferred,
                                  std::string* error_msg) {
  SessionSnapshotHeader header{};
  if (payload.size() < sizeof(header)) {
    AssignError(error_msg, "session snapshot is truncated");
    return false;
  }
  std::memcpy(&header, payload.data(), sizeof(header));
  if (header.magic != kSessionSnapshotMagic ||
      header.version !=
          SnapshotPayloadVersion(model_->RecurrentState(), model_->Kvarn())) {
    AssignError(error_msg, "session snapshot format is not supported");
    return false;
  }
  if (header.vocab_size != model_->VocabSize() || header.token_count == 0 ||
      header.policy_concurrency != model_->DecodeConcurrency() ||
      header.reserved != ((session_->AbliterationEnabled() ? 1u : 0u) |
                          (ActiveLora() ? 2u : 0u)) ||
      header.token_count > ContextSize() ||
      (header.image_identity_bytes != 0 && header.image_identity_bytes != 32) ||
      payload.size() != SessionSnapshotHostBytes(header.token_count,
                                                 header.vocab_size,
                                                 header.image_identity_bytes) +
                            header.executor_bytes) {
    AssignError(error_msg, "session snapshot does not fit this session");
    return false;
  }
  auto restored_policy = draft_length_;
  if (!restored_policy.Restore(header.draft_policy)) {
    AssignError(error_msg, "session snapshot draft policy is invalid");
    return false;
  }
  if (!speculative::PromptLookup<>::Valid(header.lookup, header.token_count)) {
    AssignError(error_msg, "session snapshot prompt-lookup state is invalid");
    return false;
  }
  const std::uint8_t* in = payload.data() + sizeof(header);
  std::vector<std::uint8_t> image_identity(in,
                                           in + header.image_identity_bytes);
  if (!image_identity.empty() &&
      !std::ranges::equal(image_identity,
                          ContinuationIdentity(header.token_count))) {
    AssignError(error_msg,
                "image snapshot requires its matching prompt attachment");
    return false;
  }
  in += header.image_identity_bytes;
  std::vector<std::int32_t> tokens(header.token_count);
  std::memcpy(tokens.data(), in, tokens.size() * sizeof(std::int32_t));
  in += tokens.size() * sizeof(std::int32_t);
  std::vector<float> logits(header.vocab_size);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);

  if (image_identity.empty())
    ConfigureVision(nullptr);
  valid_ = false;
  rocm::Executor::SnapshotInfo info;
  const auto remaining = ContextSize() - header.token_count;
  auto next_drafts = MtpEnabled()
                         ? restored_policy.Choose(remaining ? remaining - 1 : 0,
                                                  header.token_count)
                         : 0;
  if (MtpEnabled() && model_->draft_subset_) {
    // The next request's sampler/head is not known yet. Avoid discarding
    // existing scratch that either eligible policy can use after restore.
    next_drafts = std::max(
        next_drafts, restored_policy.Choose(
                         remaining ? remaining - 1 : 0, header.token_count,
                         {.kind = MtpCycleKind::kSampledSubset}));
  }
  if (!model_->executor_->RestoreSnapshot(
          *session_,
          std::span<const std::uint8_t>(
              in, static_cast<std::size_t>(header.executor_bytes)),
          &info, error_msg, next_drafts, deferred)) {
    Reset();
    return false;
  }
  if (info.position != header.token_count ||
      info.hidden_rows != header.hidden_rows) {
    Reset();
    AssignError(error_msg, "session snapshot positions are inconsistent");
    return false;
  }
  tokens_ = std::move(tokens);
  ForgetDraftContext();
  lookup_.Restore(header.lookup);
  logits_ = std::move(logits);
  hidden_base_ = info.position - info.hidden_rows;
  draft_token_ = 0;
  draft_length_ = restored_policy;
  stats_ = {};
  valid_ = true;
  return true;
}

SessionSnapshot::SessionSnapshot(std::uint64_t size)
    : data_(new std::uint8_t[size]), size_(size) {
  // Leave append-only sections untouched: a warm checkpoint borrows those
  // rows from the live session, so faulting their pages here is wasted work.
}

SessionSnapshot::~SessionSnapshot() = default;

std::span<const std::uint8_t> SessionSnapshot::bytes() const {
  if (deferred_)
    deferred_->Materialize();
  return {data_.get(), size_};
}

bool SessionSnapshot::CopyTo(
    std::span<std::uint8_t> destination) const noexcept {
  if (destination.size() != size_)
    return false;
  try {
    const auto payload = bytes();
    std::memcpy(destination.data(), payload.data(), payload.size());
    return true;
  } catch (...) {
    return false;
  }
}

bool Session::DraftReplay(std::int32_t next_token,
                          std::vector<std::int32_t>* replay,
                          std::int32_t* hidden_row,
                          std::string* error_msg) const {
  // The draft block trails the trunk: MTP position i consumes token i+1 and
  // the trunk's hidden of position i, so positions up to the current one are
  // replayed once their successor token is known. The session keeps hidden
  // rows of positions [hidden_base_, tokens_.size()).
  rocm::Executor& exec = *model_->executor_;
  const auto size = static_cast<std::uint32_t>(tokens_.size());
  const std::uint32_t mp = exec.MtpPosition(*session_);
  if (mp >= size) {
    return true;
  }
  if (mp < hidden_base_) {
    AssignError(error_msg, "draft block fell behind the kept hidden rows");
    return false;
  }
  replay->assign(tokens_.begin() + mp + 1, tokens_.end());
  replay->push_back(next_token);
  *hidden_row = static_cast<std::int32_t>(mp - hidden_base_);
  return true;
}

bool Session::DraftCatchUp(std::int32_t next_token, bool propose,
                           std::string* error_msg,
                           MtpCandidateLogits* candidates, bool draft_subset,
                           bool token_with_candidates, bool sketch) {
  std::vector<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(next_token, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty())
    return true;
  auto& exec = *model_->executor_;
  if (!exec.MtpForward(
          *session_, replay, hidden_row,
          {.token = propose && (candidates == nullptr || token_with_candidates)
                        ? &draft_token_
                        : nullptr,
           .candidates = candidates,
           .kv_only = !propose,
           .draft_subset = draft_subset,
           .sketch = propose && sketch},
          error_msg)) {
    return false;
  }
  return true;
}

bool Session::ProbeDraftChain(std::int32_t anchor, std::uint32_t depth,
                              DraftProbe* probe, std::string* error_msg) {
  const ExecutionScope execution(continuation_hooks_);
  if (!valid_ || probe == nullptr || !MtpEnabled() || tokens_.empty() ||
      depth == 0 || depth > model_->options_.max_draft_tokens) {
    AssignError(error_msg,
                "draft probe needs a synced MTP session and a depth within its "
                "loaded capacity");
    return false;
  }
  *probe = {};
  probe->tokens.resize(depth);
  probe->candidates.resize(depth);
  rocm::Executor& exec = *model_->executor_;
  const auto base = static_cast<std::uint32_t>(tokens_.size());
  valid_ = false;
  // The head choice of a greedy single-session cycle (ProposeOne with
  // MtpDraftSubsetAllowed true and no lookup bypass).
  if (!SyncDraftVocab(error_msg))
    return false;
  probe->small_head = model_->draft_subset_ &&
                      draft_vocab_.Fits(anchor, [&](std::int32_t token) {
                        return model_->InDraftSubset(token);
                      });
  // DraftCatchUp(anchor, true, ...), also reporting candidates.
  std::vector<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(anchor, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty()) {
    AssignError(error_msg, "draft probe has nothing to catch up");
    return false;
  }
  for (std::uint32_t d = 0; d < depth; ++d) {
    std::int32_t token = 0;
    const bool first = d == 0;
    const std::span<const std::int32_t> input =
        first ? std::span<const std::int32_t>(replay)
              : std::span<const std::int32_t>(&probe->tokens[d - 1], 1);
    if (!exec.MtpForward(*session_, input, first ? hidden_row : -1,
                         {.token = &token,
                          .candidates = &probe->candidates[d],
                          .draft_subset = probe->small_head},
                         error_msg)) {
      return false;
    }
    probe->tokens[d] = token;
  }
  probe->depth = depth;
  // FinishDecode's rewind: the committed catch-up rows stay, drafts go.
  exec.MtpRewind(*session_, base);
  valid_ = true;
  return true;
}

std::size_t Session::PassTokens(std::size_t remaining, bool prefill,
                                std::size_t checkpoint) const {
  const auto& exec = *model_->executor_;
  return core::plan::PassRows(
      tokens_.size(), remaining, prefill ? exec.pass_rows() : exec.max_batch(),
      prefill ? model_->PassChunk() : model_->PrefillCapacity(),
      prefill ? std::max(1U, model_->config().compress_ratio) : 1U, checkpoint,
      exec.routes().wmma_context_limit);
}

std::size_t Session::PrefillPassTokens(std::size_t remaining) const {
  return remaining == 0 ? 0 : PassTokens(remaining, true);
}

bool Session::Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
                   bool prefill, std::uint32_t boundary,
                   std::unique_ptr<SessionSnapshot>* checkpoint,
                   double* capture_ms, std::span<const std::int32_t> after,
                   const PrefillCapture& consume) {
  rocm::Executor& exec = *model_->executor_;
  // A prompt longer than one narrow pass takes wide passes when the host can
  // spare their scratch (the serving runner already asked when its step
  // allows it). Decode steps and the idle server give the scratch back.
  if (prefill && tokens.size() > exec.max_batch())
    (void)model_->AcquireWidePasses();
  for (std::size_t off = 0; off < tokens.size();) {
    const auto remaining = tokens.size() - off;
    const auto n =
        PassTokens(remaining, prefill, checkpoint || consume ? boundary : 0);
    const auto chunk = tokens.subspan(off, n);
    if (MtpEnabled() && !tokens_.empty() &&
        !DraftCatchUp(chunk[0], false, error_msg)) {
      return false;
    }
    const auto mode = prefill ? rocm::Executor::ForwardMode::kPrefill
                              : rocm::Executor::ForwardMode::kDecode;
    std::unique_ptr<rocm::PrefillCheckpoint> capture;
    if ((checkpoint || consume) && boundary > tokens_.size() &&
        boundary <= tokens_.size() + n) {
      capture = exec.MakePrefillCheckpoint(
          *session_, chunk,
          static_cast<std::uint32_t>(boundary - tokens_.size()), error_msg);
      if (!capture)
        return false;
    }
    // The chunk this loop, or the following Sync, takes next.
    const auto rest = off + n < tokens.size() ? tokens.subspan(off + n) : after;
    const auto next = rest.first(std::min<std::size_t>(
        rest.size() <= exec.pass_rows() ? std::size_t{exec.pass_rows()}
                                        : model_->PassChunk(),
        rest.size()));
    if (!exec.Forward(*session_, chunk, 1, logits_.data(), mode, error_msg,
                      capture.get(), next)) {
      return false;
    }
    const auto kept = capture && capture->tokens < n ? n - capture->tokens : n;
    hidden_base_ = static_cast<std::uint32_t>(
        tokens_.size() + n -
        std::min<std::size_t>(kept, exec.max_speculative()));
    const auto start = static_cast<std::uint32_t>(tokens_.size());
    tokens_.insert(tokens_.end(), chunk.begin(), chunk.end());
    if (!InjectDFlash(start, 0, static_cast<std::uint32_t>(n), error_msg))
      return false;
    if (capture) {
      const auto started = std::chrono::steady_clock::now();
      if (consume) {
        consume(*capture);
      } else {
        *checkpoint = SaveSnapshotImpl(
            *capture->state,
            std::span<const std::int32_t>(tokens_).first(boundary),
            capture->logits, capture->hidden_rows, error_msg,
            SnapshotMode::kBorrowed);
        if (capture_ms)
          *capture_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count();
        if (!*checkpoint)
          return false;
      }
    }
    off += n;
  }
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt, std::string* error_msg,
                   std::span<const std::int32_t> next) {
  const ExecutionScope execution(continuation_hooks_);
  return SyncImpl(prompt, error_msg, 0, nullptr, nullptr, next);
}

bool Session::SyncThrough(std::span<const std::int32_t> prompt,
                          std::uint32_t boundary,
                          std::unique_ptr<SessionSnapshot>* checkpoint,
                          std::string* error_msg, double* capture_ms) {
  const ExecutionScope execution(continuation_hooks_);
  if (!checkpoint || boundary == 0 || boundary > prompt.size() ||
      prompt.size() - boundary > model_->PrefillCheckpointTail() ||
      boundary <= tokens_.size()) {
    AssignError(error_msg,
                "checkpoint must extend the frontier in the text tail");
    return false;
  }
  checkpoint->reset();
  if (capture_ms)
    *capture_ms = 0;
  return SyncImpl(prompt, error_msg, boundary, checkpoint, capture_ms);
}

bool Session::SyncThroughComponents(std::span<const std::int32_t> prompt,
                                    std::uint32_t boundary,
                                    const PrefillCapture& capture,
                                    std::string* error_msg) {
  const ExecutionScope execution(continuation_hooks_);
  if (!capture || boundary == 0 || boundary > prompt.size() ||
      prompt.size() - boundary > model_->PrefillCheckpointTail() ||
      boundary <= tokens_.size()) {
    AssignError(
        error_msg,
        "component checkpoint must extend the frontier in the text tail");
    return false;
  }
  return SyncImpl(prompt, error_msg, boundary, nullptr, nullptr, {}, capture);
}

bool Session::SyncImpl(std::span<const std::int32_t> prompt,
                       std::string* error_msg, std::uint32_t boundary,
                       std::unique_ptr<SessionSnapshot>* checkpoint,
                       double* capture_ms, std::span<const std::int32_t> next,
                       const PrefillCapture& capture) {
  if (prompt.empty()) {
    AssignError(error_msg, "prompt is empty");
    return false;
  }
  if (prompt.size() > ContextSize()) {
    AssignError(error_msg, "prompt exceeds the session context");
    return false;
  }
  lookup_.BeginRequest();
  copy_window_ = {};
  if (!valid_)
    Reset();
  // Recurrent state cannot be rewound, so any divergence restarts the
  // session; an extension only feeds the new tail.
  std::size_t common = 0;
  while (common < tokens_.size() && common < prompt.size() &&
         tokens_[common] == prompt[common]) {
    ++common;
  }
  if (common == prompt.size() && common == tokens_.size()) {
    return true;
  }
  if (common != tokens_.size()) {
    Reset();
    common = 0;
  }
  valid_ = false;
  const bool ok = Feed(prompt.subspan(common), error_msg, true, boundary,
                       checkpoint, capture_ms, next, capture);
  valid_ = ok;
  return ok;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  // Decoding means the wide passes are over: their scratch goes back to the
  // host before this step, as later passes run beside a decoder.
  (void)model_->ReleaseWidePasses();
  const ExecutionScope execution(continuation_hooks_);
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  ApplyDynamicAbliteration();
  if (tokens_.size() >= ContextSize()) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  valid_ = false;
  const bool ok = Feed(std::span<const std::int32_t>(&token, 1), error_msg);
  valid_ = ok;
  return ok;
}

bool Session::ScoreTokens(std::span<const std::int32_t> tokens,
                          std::vector<sampling::TokenLogprobs>* scored,
                          std::string* error_msg) {
  if (!valid_ || tokens_.empty()) {
    AssignError(error_msg, "scoring needs a prefilled session");
    return false;
  }
  const std::vector<std::int32_t> prompt = tokens_;
  return ScorePrompt(prompt, tokens, scored, error_msg);
}

bool Session::ScorePrompt(std::span<const std::int32_t> prompt,
                          std::span<const std::int32_t> tokens,
                          std::vector<sampling::TokenLogprobs>* scored,
                          std::string* error_msg) {
  try {
    // A hook refusing execution (an invalid continuation slot) fails this
    // request like any other error.
    const ExecutionScope execution(continuation_hooks_);
    return ScorePromptImpl(prompt, tokens, scored, error_msg);
  } catch (const std::exception& error) {
    // CollectLogprobs refuses non-finite logits.
    valid_ = false;
    AssignError(error_msg, error.what());
    return false;
  }
}

bool Session::BeginScore(std::span<const std::int32_t> prompt,
                         std::span<const std::int32_t> tokens,
                         std::vector<sampling::TokenLogprobs>* scored,
                         ScorePlan* plan, std::string* error_msg) {
  if (prompt.empty()) {
    AssignError(error_msg, "scoring needs a prompt");
    return false;
  }
  if (tokens.empty()) {
    AssignError(error_msg, "no tokens to score");
    return false;
  }
  const auto vocab = model_->VocabSize();
  for (const auto token : tokens) {
    if (token < 0 || static_cast<std::uint32_t>(token) >= vocab) {
      AssignError(error_msg, "scored token out of range");
      return false;
    }
  }
  if (prompt.size() + tokens.size() - 1 > ContextSize()) {
    AssignError(error_msg, "scored tokens exceed the session context");
    return false;
  }
  // As SyncImpl: keep the longest common prefix; recurrent state cannot be
  // rewound, so any divergence restarts the session.
  lookup_.BeginRequest();
  copy_window_ = {};
  if (!valid_)
    Reset();
  std::size_t common = 0;
  while (common < tokens_.size() && common < prompt.size() &&
         tokens_[common] == prompt[common])
    ++common;
  if (common != tokens_.size()) {
    Reset();
    common = 0;
  }
  scored->clear();
  scored->reserve(tokens.size());
  // Global row `first` is the first whose logits score a token: the
  // prompt's last row, or after it when the session already holds the whole
  // prompt and its frontier logits.
  plan->first = prompt.size() - 1;
  if (common == prompt.size()) {
    // count 0: the selected token only, as `logprobs` without top_logprobs.
    scored->push_back(*sampling::CollectLogprobs(
        logits_, static_cast<sampling::TokenId>(tokens[0]), 0U));
    ++plan->first;
  }
  // The unfed prompt and every scored token but the last.
  plan->fed.assign(prompt.begin() + common, prompt.end());
  plan->fed.insert(plan->fed.end(), tokens.begin(), tokens.end() - 1);
  return true;
}

bool Session::ScorePromptImpl(std::span<const std::int32_t> prompt,
                              std::span<const std::int32_t> tokens,
                              std::vector<sampling::TokenLogprobs>* scored,
                              std::string* error_msg) {
  ScorePlan plan;
  if (!BeginScore(prompt, tokens, scored, &plan, error_msg))
    return false;
  const auto first = plan.first;
  const auto& fed = plan.fed;
  // The fed rows take prompt (kPrefill) passes whose rows from `first` on
  // score their successor (Executor::ForwardScoreRows), so a short prompt
  // and its answer share one pass. A prefill pass streams the routed experts
  // once for all its rows: about a fixed 0.2 s plus 0.8 ms per row, where
  // 8-row verification costs about 4.5 ms per row at any width
  // (GFX1151-KNOWHOW "Scoring speed"). Rows carry prompt arithmetic: the
  // first token is scored on a prefill row as generation samples it, and the
  // rest agree with generated (verification) logprobs to numerical error.
  // The device reduces each row to its target's log-softmax (ScoreLogprobs,
  // within about 1e-5 of sampling::CollectLogprobs' FP64 value), so only
  // those values and the frontier row come to the host.
  // Global row g scores sequence token g + 1: prompt, then `tokens`.
  const auto target = [&](std::size_t g) {
    return g + 1 < prompt.size() ? prompt[g + 1]
                                 : tokens[g + 1 - prompt.size()];
  };
  auto& exec = *model_->executor_;
  const std::size_t ratio =
      std::max<std::uint32_t>(1, model_->config().compress_ratio);
  valid_ = false;
  for (std::size_t off = 0; off < fed.size();) {
    const std::size_t start = tokens_.size();
    const std::size_t logit_from = std::max(start, first);
    const auto remaining = fed.size() - off;
    // Feed's chunking, bounded so the logit rows fit the scoring head.
    const auto n = core::plan::PassRows(
        start, remaining, exec.max_batch(), model_->PrefillCapacity(), ratio, 0,
        0, logit_from - start + exec.max_score_rows());
    const auto chunk = std::span<const std::int32_t>(fed).subspan(off, n);
    const auto logit_rows =
        start + n > logit_from ? start + n - logit_from : std::size_t{0};
    // Prefill needs the draft block caught up to the frontier (Feed).
    if (MtpEnabled() && !tokens_.empty() &&
        !DraftCatchUp(chunk[0], false, error_msg))
      return false;
    std::vector<std::int32_t> targets(logit_rows);
    for (std::size_t r = 0; r < logit_rows; ++r)
      targets[r] = target(logit_from + r);
    std::span<const rocm::ScoredLogprob> rows;
    // The last pass also keeps its frontier row, as Feed does.
    if (!exec.ForwardScoreRows(
            *session_, chunk, targets, &rows,
            off + n == fed.size() && logit_rows != 0 ? logits_.data() : nullptr,
            error_msg))
      return false;
    AppendScored(rows, targets, scored);
    hidden_base_ = static_cast<std::uint32_t>(
        start + n - std::min<std::size_t>(n, exec.max_speculative()));
    tokens_.insert(tokens_.end(), chunk.begin(), chunk.end());
    off += n;
  }
  if (scored->size() != tokens.size()) {
    AssignError(error_msg, "scoring returned an incomplete row set");
    return false;
  }
  valid_ = true;
  return true;
}

std::size_t Session::ScorePackRows(const Model& model) noexcept {
  return model.Kvarn() ? 0 : model.executor_->max_batch();
}

void Session::ScoreBatch(std::span<const ScoreRequest> requests) {
  if (requests.empty())
    return;
  const auto fail = [](const ScoreRequest& r, const std::string& error) {
    r.scored->clear();
    if (r.error)
      *r.error = error;
    *r.ok = false;
  };
  struct Packed {
    const ScoreRequest* request;
    ScorePlan plan;
  };
  std::vector<Packed> packable;
  // The model packs share: the first request's that names a session.
  const Model* model = nullptr;
  for (const auto& r : requests)
    if (r.session != nullptr) {
      model = r.session->model_.get();
      break;
    }
  for (const auto& r : requests) {
    *r.ok = false;
    if (r.session == nullptr || r.scored == nullptr) {
      if (r.scored)
        fail(r, "invalid scoring request");
      continue;
    }
    auto& session = *r.session;
    const bool distinct =
        std::ranges::count_if(requests, [&](const ScoreRequest& other) {
          return other.session == r.session;
        }) == 1;
    // KVarN and image sessions, a model whose sessions differ, and a
    // sequence longer than one pass score on their own.
    auto& exec = *session.model_->executor_;
    const bool alone = !distinct || session.model_->Kvarn() ||
                       session.session_->VisionLayout().PrefixLength() != 0 ||
                       session.model_.get() != model;
    if (alone) {
      *r.ok = distinct &&
              session.ScorePrompt(r.prompt, r.tokens, r.scored, r.error);
      if (!distinct)
        fail(r, "a scoring batch names a session twice");
      continue;
    }
    Packed item{&r, {}};
    try {
      const ExecutionScope execution(session.continuation_hooks_);
      if (!session.BeginScore(r.prompt, r.tokens, r.scored, &item.plan,
                              r.error)) {
        *r.ok = false;
        continue;
      }
    } catch (const std::exception& error) {
      session.valid_ = false;
      fail(r, error.what());
      continue;
    }
    if (item.plan.fed.empty()) {
      // The frontier already scored the only token.
      session.valid_ = true;
      *r.ok = true;
      continue;
    }
    if (item.plan.fed.size() > exec.max_batch()) {
      *r.ok = session.ScorePrompt(r.prompt, r.tokens, r.scored, r.error);
      continue;
    }
    packable.push_back(std::move(item));
  }
  if (packable.empty())
    return;
  auto& exec = *packable.front().request->session->model_->executor_;
  // Greedy packs of at most max_batch() rows and kScorePackSessions sessions.
  for (std::size_t begin = 0; begin < packable.size();) {
    std::size_t end = begin;
    std::size_t rows = 0;
    const auto body_terms =
        packable[begin].request->session->session_->HasBodyTerms();
    while (end < packable.size() &&
           packable[end].request->session->session_->HasBodyTerms() ==
               body_terms &&
           end - begin < rocm::Executor::kScorePackSessions &&
           rows + packable[end].plan.fed.size() <= exec.max_batch())
      rows += packable[end++].plan.fed.size();
    const auto pack = std::span(packable).subspan(begin, end - begin);
    begin = end;
    std::vector<rocm::Executor::LaneRequest> items;
    std::deque<ExecutionScope> scopes;
    std::string pack_error;
    bool ok = true;
    try {
      for (auto& p : pack) {
        auto& session = *p.request->session;
        scopes.emplace_back(session.continuation_hooks_);
        session.valid_ = false;
        // Its rows score the tokens BeginScore left, in order.
        items.push_back(
            {session.session_.get(), p.plan.fed,
             std::span(p.request->tokens).subspan(p.request->scored->size())});
      }
      std::span<const rocm::ScoredLogprob> rows;
      ok = exec.ScorePacked(items, &rows, &pack_error);
      for (std::size_t i = 0, q = 0; ok && i < pack.size(); ++i) {
        const auto count = items[i].targets.size();
        AppendScored(rows.subspan(q, count), items[i].targets,
                     pack[i].request->scored);
        q += count;
      }
    } catch (const std::exception& error) {
      ok = false;
      pack_error = error.what();
    }
    scopes.clear();
    std::vector<std::size_t> retry;
    for (std::size_t i = 0; i < pack.size(); ++i) {
      const auto& p = pack[i];
      const auto& r = *p.request;
      auto& session = *r.session;
      // The draft block did not run, and a failed pack may have advanced any
      // session: either way the session resets before its next use.
      session.valid_ = false;
      if (ok && r.scored->size() == r.tokens.size()) {
        session.tokens_.insert(session.tokens_.end(), p.plan.fed.begin(),
                               p.plan.fed.end());
        *r.ok = true;
        continue;
      }
      retry.push_back(i);
    }
    // One request's failure (cancellation, KV rows, a non-finite row) fails
    // the pack: score each of its requests on its own so that only the
    // offending one fails. Reset every one first, so the rows the pack wrote
    // return to a shared KV pool before any retry claims rows, and each
    // retry starts from a valid, empty session.
    for (const auto i : retry) {
      const auto& r = *pack[i].request;
      try {
        r.session->Reset();
      } catch (const std::exception& error) {
        fail(r, error.what());
      }
    }
    for (const auto i : retry) {
      const auto& r = *pack[i].request;
      if (!r.session->valid_)
        continue;  // its reset failed above
      *r.ok = r.session->ScorePrompt(r.prompt, r.tokens, r.scored, r.error);
      if (!*r.ok && r.error && r.error->empty())
        *r.error = pack_error.empty() ? "scoring failed" : pack_error;
    }
  }
}

struct Session::PendingDecode {
  bool device_logits{};
  std::optional<sampling::TokenId> correction;
  std::vector<std::int32_t> chain;
  std::vector<MtpProposal> proposals;
  std::uint32_t base{0};
  bool speculative{false};
  bool sampled{false};
  /// A greedy chain under an active Han scale or logit bias: its heads also
  /// return candidates and each draft is their adjusted argmax
  /// (AppendDraft).
  bool scaled_greedy{false};
  bool gpu_greedy{false};
  bool gpu_verification{false};
  std::size_t width{0};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{0};
  MtpCandidateLogits candidates;
  std::int32_t draft{0};
  bool draft_subset{false};  ///< this cycle drafts through the subset head
  bool planned_greedy{false};
  /// Trailing chain tokens copied by prompt lookup (after the MTP drafts).
  std::uint32_t lookup{0};
  /// Committed index the copied tokens were taken from.
  std::size_t lookup_start{0};
  /// Identical copy budget in isolated and batched execution; zero on the
  /// request's first speculative step.
  std::size_t lookup_cap{0};
  /// How the length controller prices this cycle (MtpCyclePricing).
  MtpPricing pricing;
  /// A copy-only cycle here may verify more than max_speculative() rows.
  bool wide{false};
  /// Row of the verification pass holding chain[0] (a batch offset).
  std::uint32_t tap_row{0};
  /// PrepareResolve accepted the anchor and Executor::ReadBatch delivered
  /// what ResolveDecode reads from the device.
  bool prepared{false};
  /// Prepared: every verification row is in verify_logits_.
  bool host_rows{false};
};

// Each call borrows storage from its decode operation. Candidate masses, RNG
// and native row handles stay with the lane until the target commits its
// prefix.
struct Session::ProposalWork {
  ProposalWork(std::span<PendingDecode> lanes, std::string* error,
               unsigned active, unsigned loaded,
               std::optional<std::uint32_t> count = {},
               std::span<const DecodeRequest> group = {})
      : pending(lanes),
        error_msg(error),
        occupancy(active),
        residents(loaded),
        batch_drafts(count),
        batch(group) {}
  std::span<PendingDecode> pending;
  std::string* error_msg;
  std::uint32_t occupancy;
  std::uint32_t residents;
  std::optional<std::uint32_t> batch_drafts{};
  std::span<const DecodeRequest> batch{};

  using Boundary = MtpDraftBoundary;
  static Boundary SaveBoundary(const DecodeRequest& r) {
    auto& s = *r.session;
    return {r.sampler->SaveDrawState(),
            s.draft_length_,
            s.model_->executor_->MtpPosition(*s.session_),
            {s.lookup_.Save(), s.draft_token_}};
  }
  static void RestoreBoundary(const DecodeRequest& r, const Boundary& b) {
    auto& s = *r.session;
    r.sampler->RestoreDrawState(b.draws);
    s.lookup_.Restore(b.extra.lookup);
    s.draft_length_ = b.history;
    s.model_->executor_->MtpRewind(*s.session_, b.position);
    s.draft_token_ = b.extra.token;
    s.valid_ = true;
  }
  PendingDecode* Propose(const DecodeRequest& request) {
    return ProposeOne(request, &pending.front(), error_msg, false, std::nullopt,
                      occupancy, residents)
               ? &pending.front()
               : nullptr;
  }
  std::optional<std::span<PendingDecode>> ProposeBatch(
      std::span<const DecodeRequest> requests) const;
  /// DraftCatchUpBatch's SubmitMtpBatch items; `replays` holds their
  /// tokens.
  static bool CatchUpItems(std::span<const AdvanceRequest> requests,
                           std::span<const std::uint8_t> propose,
                           std::vector<std::vector<std::int32_t>>* replays,
                           std::vector<rocm::Executor::MtpBatchItem>* items,
                           std::string* error_msg);

  std::size_t VerificationRows(std::size_t index,
                               const PendingDecode& lane) const {
    return batch[index].session->session_->Cancelled() ? 0 : lane.chain.size();
  }

private:
  static bool ProposeOne(const DecodeRequest& request, PendingDecode* pending,
                         std::string* error_msg, bool defer_head = false,
                         std::optional<std::uint32_t> batch_drafts = {},
                         std::uint32_t occupancy = 1,
                         std::uint32_t residents = 1);
  static void SelectScaledDraft(PendingDecode& pending);
  static void AppendDraft(PendingDecode& pending);
  /// Appends copies within the prepared budget, stopping at EOG when enabled.
  static bool AppendLookup(Session& session, PendingDecode& pending,
                           bool stop_at_eos, std::size_t minimum = 1,
                           bool require_resume = false);
  /// Execute the active draft blocks together. Positions, draws and target
  /// verification stay with each lane, including mixed AR/speculative calls.
  static bool ProposeDFlash(std::span<const DecodeRequest> requests,
                            std::span<PendingDecode> pending,
                            std::string* error_msg);
  static bool FinishDFlash(const DecodeRequest& request, PendingDecode* pending,
                           const core::speculative::DraftProposal& proposal,
                           std::string* error_msg);
};

bool Session::DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                std::span<const std::uint8_t> propose) {
  if (requests.empty())
    return true;
  if (!propose.empty() && propose.size() != requests.size()) {
    AssignError(error_msg, "draft catch-up head count differs from requests");
    return false;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::vector<std::vector<std::int32_t>> replays;
  std::vector<rocm::Executor::MtpBatchItem> items;
  return ProposalWork::CatchUpItems(requests, propose, &replays, &items,
                                    error_msg) &&
         (items.empty() || exec.SubmitMtpBatch(items, error_msg));
}

bool Session::ProposalWork::CatchUpItems(
    std::span<const AdvanceRequest> requests,
    std::span<const std::uint8_t> propose,
    std::vector<std::vector<std::int32_t>>* replays,
    std::vector<rocm::Executor::MtpBatchItem>* items, std::string* error_msg) {
  replays->assign(requests.size(), {});
  items->clear();
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    if (!session.MtpEnabled())
      continue;
    std::int32_t hidden_row = 0;
    if (!session.DraftReplay(requests[i].token, &(*replays)[i], &hidden_row,
                             error_msg))
      return false;
    if ((*replays)[i].empty())
      continue;
    items->push_back({session.session_.get(), (*replays)[i], hidden_row,
                      propose.empty() || !propose[i]});
  }
  return true;
}

void Session::ProposalWork::SelectScaledDraft(PendingDecode& pending) {
  // The device head takes the raw argmax. Rank the head's top candidates as
  // the target does, so its Han and logit-bias offsets (and penalties)
  // cannot reject every biased draft. Idempotent until the next head
  // overwrites the candidates.
  const auto size = pending.candidates.size;
  const auto best =
      pending.draft_sampler
          ->Distribution(std::span(pending.candidates.logits).first(size),
                         std::span(pending.candidates.ids).first(size))
          .best_token();
  pending.draft = static_cast<std::int32_t>(pending.candidates.ids[best]);
}

void Session::ProposalWork::AppendDraft(PendingDecode& pending) {
  if (pending.scaled_greedy) {
    SelectScaledDraft(pending);
    pending.draft_sampler->Accept(
        static_cast<sampling::TokenId>(pending.draft));
  }
  if (pending.sampled) {
    pending.proposals.push_back(SampleMtpProposal(
        pending.candidates, *pending.draft_sampler, &pending.draft_rng));
    pending.draft = static_cast<std::int32_t>(pending.proposals.back().token);
    pending.draft_sampler->Accept(pending.proposals.back().token);
  }
  pending.chain.push_back(pending.draft);
}

bool Session::ProposalWork::AppendLookup(Session& session,
                                         PendingDecode& pending,
                                         bool stop_at_eos, std::size_t minimum,
                                         bool require_resume) {
  const auto cap = pending.lookup_cap;
  if (pending.chain.size() >= cap) {
    return false;
  }
  if (stop_at_eos && session.model_->IsStopToken(pending.chain.back())) {
    return false;
  }
  const auto match = session.lookup_.Find(
      session.tokens_, pending.chain,
      pending.sampled ? speculative::PromptLookup<>::kSampledMinMatch
                      : speculative::PromptLookup<>::kMinMatch,
      require_resume);
  if (match.length == 0) {
    return false;
  }
  const std::size_t available =
      std::min(cap - pending.chain.size(),
               session.lookup_.IndexedTokens() - match.start);
  const auto source =
      std::span(session.tokens_).subspan(match.start, available);
  const auto logical = session.model_->config().GenerationVocabSize();
  const auto end = std::ranges::find_if(source, [logical](auto token) {
    return static_cast<std::uint32_t>(token) >= logical;
  });
  if (static_cast<std::size_t>(end - source.begin()) < minimum)
    return false;
  std::size_t count = 0;
  for (auto it = source.begin(); it != end; ++it, ++count) {
    const std::int32_t token = *it;
    pending.chain.push_back(token);
    if (pending.sampled) {
      // A point-mass proposal: accepted with the target's p(token), and a
      // rejection resamples from the target with the token removed.
      MtpProposal proposal;
      proposal.ids[0] = static_cast<sampling::TokenId>(token);
      proposal.probabilities[0] = 1.0F;
      proposal.size = 1;
      proposal.token = proposal.ids[0];
      proposal.probability = 1.0F;
      proposal.copied = true;
      pending.proposals.push_back(proposal);
    }
    if (stop_at_eos && session.model_->IsStopToken(token)) {
      ++count;
      break;
    }
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = match.start;
  pending.width = pending.chain.size();
  return count != 0;
}

bool Session::ProposalWork::ProposeOne(
    const DecodeRequest& request, PendingDecode* pending,
    std::string* error_msg, bool defer_head,
    std::optional<std::uint32_t> batch_drafts, std::uint32_t occupancy,
    std::uint32_t residents) {
  auto& session = *request.session;
  const auto max_tokens = request.max_tokens;
  auto& sampler = *request.sampler;
  auto* result = request.result;
  const bool stop_at_eos = request.stop_at_eos;
  if (result == nullptr || max_tokens == 0 || session.tokens_.empty()) {
    AssignError(
        error_msg,
        "decode needs an output, a positive budget and a synced prompt");
    return false;
  }
  *result = {};
  const auto is_stop = [&](std::int32_t token) {
    return stop_at_eos && session.model_->IsStopToken(token);
  };
  rocm::Executor& exec = *session.model_->executor_;
  const std::size_t room = session.ContextSize() - session.tokens_.size();
  const std::size_t cap =
      std::min<std::size_t>({max_tokens, room, exec.max_speculative()});
  // Head eligibility is MtpDraftSubsetAllowed. Sampled cohorts are never
  // jointly planned (DecodeBatchImpl), so a sampled request decides the same
  // way alone and in any batch. A greedy request decoding alone has no
  // peers to delay, so it drafts as on one session. Every request keeps the
  // established length controller and AR backoff.
  const bool allow_subset = MtpDraftSubsetAllowed(
      sampler.config().uses_random_sampling(),
      session.model_->DecodeConcurrency(), occupancy, batch_drafts.has_value());
  pending->pricing = MtpCyclePricing(
      sampler.config().uses_random_sampling(), sampler.config().seed >= 0,
      batch_drafts.has_value(), occupancy, *session.model_->cycle_costs_);
  pending->planned_greedy =
      batch_drafts.has_value() && !sampler.config().uses_random_sampling();
  // A serial greedy cycle, on any session count, stops its chain by draft
  // confidence (MtpConfidenceRuleApplies) once it has observed acceptance.
  // Until then the length controller's conservative first width applies, as
  // for every other request: widening a short reply's first cycle slowed it.
  // The controller observes every cycle and decides its AR backoff; after the
  // first observation its chosen width is not used.
  const bool confidence_rule =
      session.model_->options_.width_mode ==
          core::speculative::WidthMode::kAdaptive &&
      MtpCycleScope{
          .sampled = sampler.config().uses_random_sampling(),
          .planned_batch = batch_drafts.has_value(),
          .deferred_head = defer_head,
          .occupancy = occupancy,
          .explored = session.draft_length_.State().explored_depth != 0}
          .ConfidenceApplies();
  const auto base = session.Position();
  const bool sampled = sampler.config().uses_random_sampling();
  // A pass without taps (scoring or snapshot restore) needs one target
  // step to re-seed the drafter. Greedy blocks pay the cost of the whole
  // cohort. A sampled lane keeps the same width and draws with any peers.
  const bool block = session.dflash_ && cap > 1 &&
                     session.dflash_->GetInjectedContextLength() == base;
  const auto width = block ? 1U + session.dflash_length_->Choose(
                                      static_cast<std::uint32_t>(cap - 1), base,
                                      sampled ? 1U : occupancy)
                           : session.draft_length_.VerificationRows(
                                 cap, session.MtpEnabled(), batch_drafts,
                                 confidence_rule, base, pending->pricing);
  if (width == 0) {
    result->stop = true;
    return true;
  }
  const auto logical = session.model_->config().GenerationVocabSize();
  const auto anchor = static_cast<std::int32_t>(
      sampler.Sample(std::span(session.logits_).first(logical)));
  auto anchor_logprobs = sampling::CollectLogprobs(
      session.logits_, anchor, sampler.config().logprobs, logical);
  if (is_stop(anchor)) {
    result->terminal_logprobs = std::move(anchor_logprobs);
    result->stop = true;
    return true;
  }
  if (anchor_logprobs)
    result->logprobs.push_back(std::move(*anchor_logprobs));
  pending->chain = {anchor};
  pending->base = base;
  if (width < 2 || (!block && !session.MtpEnabled())) {
    if (session.MtpEnabled() && !defer_head &&
        !session.DraftCatchUp(anchor, false, error_msg)) {
      return false;
    }
    return true;
  }

  const bool gpu_greedy = sampler.config().temperature == 0.0F;
  const bool gpu_verification =
      gpu_greedy || rocm::Executor::CanCompactMtpVerification(sampler);
  // A cycle-local proposal stream needs no pending RNG state in snapshots.
  // Target verification keeps its own draws after this independent seed.
  pending->draft_rng =
      sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
  pending->draft_sampler = sampler.WithoutConstraint();
  pending->draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
  pending->draft = session.draft_token_;
  pending->width = width;
  pending->speculative = true;
  pending->sampled = sampled;
  pending->scaled_greedy = !sampled && (sampler.config().han_bias() != 0 ||
                                        sampler.config().logit_bias_active());
  pending->gpu_greedy = gpu_greedy;
  pending->gpu_verification = gpu_verification;
  const auto logit_values =
      std::size_t{exec.max_speculative()} * session.model_->VocabSize();
  if (!gpu_verification && session.verify_logits_.size() < logit_values) {
    session.verify_logits_.resize(logit_values);
  }
  // Both execution paths use the same request-local copy rule. Scheduling
  // a peer must not change a sampled request's proposals or RNG sequence.
  // A request's first speculative step copies nothing (see
  // speculative::PromptLookup<>).
  // Sampled copies require an established match after a neural step.
  // A diffusion block proposes all rows together and has no such step.
  constexpr std::size_t min_copy = 3;
  if ((!sampled || session.MtpEnabled()) && session.lookup_.Step(base) &&
      (session.MtpEnabled() || cap > min_copy))
    pending->lookup_cap = cap;
  if (pending->lookup_cap != 0) {
    session.lookup_.Extend(session.tokens_, sampled);
  }
  // A session decoding alone may verify a copy wider than the MTP chain
  // (Executor::ForwardWide): the shared projections read their weights
  // once for every row. The width grows only while whole copies are
  // accepted, so a copy that diverges costs at most the last width.
  // Sampled requests qualify when nothing replays them (no seed) and their
  // rows verify compactly on the device. Batched cycles (defer_head) and
  // seeded requests keep the ordinary width, so their proposals and draws
  // do not depend on scheduling. A serial step priced for a cohort
  // (occupancy > 1) keeps it too, matching its batched execution. So does
  // a step taken while the server holds another request (residents > 1):
  // a peer that is queued or prefilling would wait for the whole wide pass.
  pending->wide = session.MtpEnabled() &&
                  session.model_->options_.width_mode ==
                      core::speculative::WidthMode::kAdaptive &&
                  !defer_head && occupancy <= 1 && residents <= 1 &&
                  pending->lookup_cap != 0 &&
                  (gpu_greedy || (sampled && sampler.config().seed < 0 &&
                                  rocm::Executor::CanCompactWideVerification(
                                      sampler, exec.max_copy_rows())));
  const std::size_t wide_rows =
      pending->wide ? std::min<std::size_t>(
                          {max_tokens, room, exec.max_copy_rows(),
                           session.copy_window_.Rows(exec.max_speculative())})
                    : 0;
  if (wide_rows > pending->lookup_cap)
    pending->lookup_cap = wide_rows;
  // A sampled copy can skip the neural head only after an accepted copy
  // established its source and a full sampled match still holds. New or
  // short matches retain the neural proposal: replacing it based only on
  // shared syntax previously regressed an identical Pi code write by 9%.
  if (AppendLookup(session, *pending, stop_at_eos, min_copy, sampled)) {
    return block || defer_head ||
           session.DraftCatchUp(anchor, false, error_msg);
  }
  if (block)
    return defer_head || ProposeDFlash(std::span(&request, 1),
                                       std::span(pending, 1), error_msg);
  // Only a copy-only cycle verifies wide: MTP drafts keep the ordinary width.
  pending->lookup_cap = std::min(pending->lookup_cap, cap);
  if (allow_subset && !session.SyncDraftVocab(error_msg))
    return false;
  pending->draft_subset =
      allow_subset && session.model_->draft_subset_ &&
      session.draft_vocab_.Fits(anchor, [&](std::int32_t token) {
        return session.model_->InDraftSubset(token);
      });
  // Wider verification slowed short resumed replies in matched controls.
  // Keep the established costs within two blocks of the remaining budget.
  // Full target rows (for example, active tool constraints) also keep their
  // original costs; the smaller-head curve does not price their transfers.
  if (sampled && gpu_verification && pending->draft_subset &&
      std::min(max_tokens, room) > 2 * exec.max_speculative()) {
    pending->pricing.kind = MtpCycleKind::kSampledSubset;
    // Price the head actually used, after vocabulary fallback and the copy
    // bypass. A seeded request's pricing reads no timings (MtpCyclePricing).
    if (!batch_drafts)
      pending->width = session.draft_length_.VerificationRows(
          cap, true, batch_drafts, false, base, pending->pricing);
  }
  const bool candidates = sampled || confidence_rule || pending->scaled_greedy;
  // A confidence-rule cycle reads only the argmax and the candidates near
  // it, so its drafts may score the prefix through the head's two-bit
  // sketch (Executor::DraftLogits). A Han or logit-bias rerank
  // (SelectScaledDraft) can reach candidates beyond the sketch's margin, so
  // scaled greedy keeps the full copy.
  const bool sketch = confidence_rule && !pending->scaled_greedy;
  if (!defer_head &&
      !session.DraftCatchUp(
          anchor, true, error_msg, candidates ? &pending->candidates : nullptr,
          pending->draft_subset, confidence_rule || pending->scaled_greedy,
          sketch)) {
    return false;
  }
  pending->draft = session.draft_token_;
  if (defer_head)
    return true;
  MtpConfidenceRule rule;
  return ProposeMtpChain(
      *pending,
      [&]() -> MtpConfidenceRule::Decision {
        if (!confidence_rule)
          return {true, true};
        if (pending->scaled_greedy)
          SelectScaledDraft(*pending);
        return rule.Step(pending->chain.size() - 1,
                         DraftConfidence(pending->candidates, pending->draft));
      },
      [&] { AppendDraft(*pending); },
      [&] {
        return stop_at_eos &&
               session.model_->IsStopToken(pending->chain.back());
      },
      [&] { return AppendLookup(session, *pending, stop_at_eos); },
      [&] {
        return exec.MtpForward(
            *session.session_,
            std::span<const std::int32_t>(&pending->draft, 1), -1,
            {.token = sampled ? nullptr : &pending->draft,
             .candidates = candidates ? &pending->candidates : nullptr,
             .draft_subset = pending->draft_subset,
             .sketch = sketch},
            error_msg);
      });
}

rocm::BatchReadback Session::PrepareResolve(const DecodeRequest& request,
                                            PendingDecode& pending,
                                            std::uint32_t row) {
  auto& sampler = *request.sampler;
  auto& exec = *model_->executor_;
  const auto k = static_cast<std::uint32_t>(pending.chain.size());
  // As ResolveDecode decides after accepting the anchor.
  sampler.Accept(static_cast<sampling::TokenId>(pending.chain.front()));
  pending.prepared = true;
  if (!pending.speculative)
    return {.row = row, .logits = logits_.data(), .rows = 1};
  const auto drafts = std::span<const std::int32_t>(pending.chain).subspan(1);
  if (pending.gpu_greedy) {
    verify_greedy_.resize(k - 1);
    return {.row = row,
            .sampler = &sampler,
            .drafts = drafts,
            .greedy = verify_greedy_};
  }
  if (pending.gpu_verification &&
      rocm::Executor::CanCompactMtpVerification(sampler) &&
      (k <= rocm::kDecodeRows ||
       rocm::Executor::CanCompactWideVerification(sampler, k))) {
    verify_candidates_.resize(k - 1);
    return {.row = row,
            .sampler = &sampler,
            .drafts = drafts,
            .sampled = verify_candidates_};
  }
  verify_logits_.resize(std::max<std::size_t>(
      verify_logits_.size(),
      std::size_t{std::max(exec.max_speculative(), k)} * model_->VocabSize()));
  pending.host_rows = true;
  return {.row = row, .logits = verify_logits_.data(), .rows = k};
}

std::size_t Session::ResolveDecode(const DecodeRequest& request,
                                   PendingDecode& pending,
                                   std::string* error_msg) {
  auto& sampler = *request.sampler;
  auto* result = request.result;
  auto& exec = *model_->executor_;
  const auto& chain = pending.chain;
  const auto& proposals = pending.proposals;
  const bool sampled = pending.sampled;
  const bool gpu_greedy = pending.gpu_greedy;
  const bool gpu_verification = pending.gpu_verification;
  const auto anchor = chain.front();
  const auto k = static_cast<std::uint32_t>(chain.size());
  const auto vocab = model_->VocabSize();
  const auto logical = model_->config().GenerationVocabSize();
  const auto is_stop = [&](std::int32_t token) {
    return request.stop_at_eos && model_->IsStopToken(token);
  };
  const bool prepared = pending.prepared;
  if (!prepared)
    sampler.Accept(static_cast<sampling::TokenId>(anchor));
  if (!pending.speculative)
    return 1;
  if (gpu_greedy && !prepared) {
    verify_greedy_.resize(k - 1);
    if (!exec.GreedyMtpPredictions(verify_greedy_, sampler,
                                   std::span(chain).subspan(1), error_msg))
      return false;
  }
  // Full-row verification starts on the host. Compact verification may
  // download a suffix later if the target constraint changes.
  std::uint32_t first_host_row = gpu_verification && !pending.host_rows ? k : 0;
  const auto download_remaining = [&](std::uint32_t first) {
    verify_logits_.resize(std::max<std::size_t>(exec.max_speculative(), k) *
                          vocab);
    auto rows =
        std::span(verify_logits_).subspan(first * vocab, (k - first) * vocab);
    if (!exec.ReadVerificationRows(first, rows, error_msg))
      return false;
    first_host_row = first;
    return true;
  };
  if (gpu_verification && !gpu_greedy && !prepared) {
    verify_candidates_.resize(k - 1);
    // Accepting the anchor may activate a tool grammar, reasoning budget,
    // or exceed the bounded penalty workspace. Keep the complete-row path.
    if (!rocm::Executor::CanCompactMtpVerification(sampler) ||
        (k > rocm::kDecodeRows &&
         !rocm::Executor::CanCompactWideVerification(sampler, k))) {
      if (!download_remaining(0))
        return false;
    } else if (!exec.SampledMtpCandidates(verify_candidates_, sampler,
                                          std::span(chain).subspan(1),
                                          error_msg)) {
      return false;
    }
  }
  using Loop = core::speculative::VerificationLoop;
  const auto target_row = [&](std::size_t index,
                              std::int32_t draft) -> Loop::TargetRow {
    const auto row = static_cast<std::uint32_t>(index);
    if (gpu_greedy && first_host_row == k) {
      const auto& prediction = verify_greedy_[row];
      if (!std::isfinite(prediction.value)) {
        AssignError(error_msg, "logit distribution contains no finite values");
        return {0, Loop::RowKind::kUnavailable};
      }
      if (sampler.CanSelectArgmax(prediction.index, /*penalties_applied=*/true))
        return {static_cast<sampling::TokenId>(prediction.index),
                is_stop(prediction.index) ? Loop::RowKind::kStop
                                          : Loop::RowKind::kTarget};
      // Fetch the forbidden argmax and its suffix once for masked selection.
      if (!download_remaining(row))
        return {0, Loop::RowKind::kUnavailable};
    }
    if (sampled) {
      if (first_host_row == k && sampler.NeedsConstraintMask() &&
          !download_remaining(row))
        return {0, Loop::RowKind::kUnavailable};
      const auto verified =
          first_host_row == k
              ? VerifyMtpProposal(verify_candidates_[row], logical,
                                  proposals[row], sampler)
              : VerifyMtpProposal(std::span<const float>(verify_logits_)
                                      .subspan(row * vocab, logical),
                                  proposals[row], sampler);
      return {verified.token, is_stop(static_cast<std::int32_t>(verified.token))
                                  ? Loop::RowKind::kStop
                              : verified.accepted ? Loop::RowKind::kTarget
                                                  : Loop::RowKind::kResidual};
    }
    const auto raw =
        std::span<const float>(verify_logits_).subspan(row * vocab, logical);
    return core::speculative::SelectDeferredTarget(
        raw, static_cast<sampling::TokenId>(draft), sampler, is_stop);
  };
  const auto prefix = Loop::ResolvePrepared(
      std::span<const std::int32_t>(chain).subspan(1), target_row,
      [&](std::size_t, std::int32_t token) {
        sampler.Accept(static_cast<sampling::TokenId>(token));
      });
  if (prefix.frontier && prefix.frontier->kind == Loop::RowKind::kUnavailable)
    return false;
  result->stop =
      prefix.frontier && prefix.frontier->kind == Loop::RowKind::kStop;
  const auto keep = static_cast<std::uint32_t>(prefix.CommittedInputs());
  const auto stop_token =
      result->stop ? std::optional<std::int32_t>(prefix.frontier->token)
                   : std::nullopt;
  if (sampler.config().logprobs) {
    const auto rows = keep - 1 + (stop_token ? 1 : 0);
    // Reuse the unchanged verification logits already downloaded. Compact
    // verification without a fallback needs temporary storage only for
    // this request's accepted rows, even for a wide copy.
    std::vector<float> temporary;
    if (first_host_row == k)
      temporary.resize(std::size_t{rows} * vocab);
    auto raw = std::span(first_host_row == k ? temporary : verify_logits_)
                   .first(std::size_t{rows} * vocab);
    auto missing =
        raw.first(std::size_t{std::min(rows, first_host_row)} * vocab);
    if (!missing.empty() && !exec.ReadVerificationRows(0, missing, error_msg))
      return false;
    auto values = CollectRowLogprobs(
        raw, vocab, rows,
        [&](std::uint32_t i) {
          return i + 1 < keep ? chain[i + 1] : *stop_token;
        },
        sampler.config().logprobs, logical);
    for (std::uint32_t i = 0; i + 1 < keep; ++i)
      result->logprobs.push_back(std::move(*values[i]));
    if (stop_token)
      result->terminal_logprobs = std::move(values[keep - 1]);
  }
  pending.device_logits = first_host_row == k;
  if (prefix.frontier && prefix.frontier->kind == Loop::RowKind::kResidual)
    pending.correction = prefix.frontier->token;
  return keep;
}
bool Session::RetainTarget(const PendingDecode& pending, std::uint32_t keep,
                           std::string* error_msg) {
  if (!pending.speculative)
    return true;
  auto& exec = *model_->executor_;
  const auto vocab = model_->VocabSize();
  if (!exec.Rollback(*session_, keep, error_msg,
                     pending.device_logits ? logits_.data() : nullptr)) {
    return false;
  }
  if (!pending.device_logits) {
    std::copy_n(verify_logits_.data() + (keep - 1) * vocab, vocab,
                logits_.begin());
  }
  return true;
}
bool Session::PublishDecode(const DecodeRequest& request,
                            const PendingDecode& pending, std::uint32_t keep,
                            std::string* error_msg) {
  auto& exec = *model_->executor_;
  const auto& chain = pending.chain;
  const auto k = static_cast<std::uint32_t>(chain.size()), base = pending.base;
  auto* result = request.result;
  return core::speculative::VerificationLoop::CommitDraft(
      keep,
      [&] {
        if (pending.speculative && MtpEnabled())
          exec.MtpRewind(*session_, base);
      },
      [&](std::size_t count) {
        hidden_base_ = base;
        if (pending.speculative && MtpEnabled() &&
            count > exec.max_speculative()) {
          if (!exec.MtpForward(*session_,
                               std::span(chain).subspan(1, count - 1), 0,
                               {.kv_only = true}, error_msg) ||
              !exec.KeepHiddenRow(*session_, count - 1, error_msg))
            return false;
          hidden_base_ = base + count - 1;
        }
        return true;
      },
      [&](std::uint32_t keep) {
        tokens_.insert(tokens_.end(), chain.begin(), chain.begin() + keep);
        result->tokens.assign(chain.begin(), chain.begin() + keep);
        if (!pending.speculative) {
          draft_length_.ObserveArToken();
          return true;
        }
        stats_.cycles += 1;
        stats_.drafted += k - 1;
        stats_.accepted += keep - 1;
        stats_.small_head_cycles += pending.draft_subset;
        // Copied proposals trail the MTP drafts. After a fully accepted MTP
        // part, the length controller also counts the accepted copied tokens as
        // accepted drafts: a copy that ended drafting early would otherwise
        // make a perfect chain look short, and the controller would probe
        // shallower afterwards. A rejected copy says nothing about the MTP
        // head, so it is not a failure.
        const std::uint32_t mtp_drafts = k - 1 - pending.lookup;
        const std::uint32_t mtp_accepted = std::min(keep - 1, mtp_drafts);
        stats_.lookup += pending.lookup;
        stats_.lookup_accepted += keep - 1 - mtp_accepted;
        if (pending.lookup != 0) {
          lookup_.Observe(pending.lookup_start, pending.lookup,
                          keep - 1 - mtp_accepted);
          // Only a copy-only cycle that may verify wide sets the width
          // (ProposeOne): two whole copies in a row at the current width
          // double it, and any rejected copy returns it to the ordinary width.
          if (mtp_drafts == 0 && pending.wide)
            copy_window_.Observe(k, keep == k, true, exec.max_speculative(),
                                 exec.max_copy_rows());
        }
        const bool mtp_all = mtp_accepted == mtp_drafts;
        const std::uint32_t observed = mtp_all ? keep - 1 : mtp_accepted;
        // A target stop ends the request; it does not classify the remaining
        // proposals as failed predictions.
        if (dflash_length_) {
          // A copied suffix gives no evidence about diffusion proposals.
          if (!pending.lookup)
            dflash_length_->Observe(keep - 1, result->stop ? keep - 1 : k - 1);
        } else {
          draft_length_.Observe(observed,
                                result->stop || mtp_all ? observed : mtp_drafts,
                                base, pending.pricing, pending.planned_greedy);
        }

        if (pending.correction)
          request.sampler->DeferSample(*pending.correction);
        return true;
      });
}

void Session::ForgetDraftContext() noexcept {
  draft_vocab_stale_ = true;
  split_backoff_ = {};
  spare_wait_ = 0;
  // Snapshots carry no diffusion cache. Re-seed it on the next target pass.
  if (dflash_) {
    dflash_->Reset();
    dflash_length_->Reset();
  }
}

bool Session::InjectDFlash(std::uint32_t position, std::uint32_t pass_row,
                           std::uint32_t rows, std::string* error_msg) {
  if (!dflash_ || rows == 0)
    return true;
  const auto& exec = *model_->executor_;
  const auto first = exec.DFlashTapFirstRow();
  const auto captured = exec.DFlashTapRows();
  if (pass_row < first) {
    // A long pass keeps only its last rows: a block attends one window.
    const auto skipped = std::min(rows, first - pass_row);
    pass_row += skipped;
    position += skipped;
    rows -= skipped;
  }
  // Rows no pass captured leave a gap: the next injection restarts the
  // drafter's history (InjectTargetContextDevice).
  if (rows == 0 || pass_row + rows > first + captured)
    return true;
  try {
    if (dflash_->InjectTargetContextDevice(
            exec.DFlashTaps() + std::size_t{pass_row - first} *
                                    dflash_->GetTargetFeaturesSize(),
            position, rows))
      return true;
    AssignError(error_msg, "DFlash-2 context injection was refused");
  } catch (const std::exception& exception) {
    AssignError(error_msg, exception.what());
  }
  return false;
}

namespace {

/// The selector's top candidates of one drafted position as a proposal q:
/// the distribution the GPU drew `token` from. As SampleMtpProposal's, its
/// masses are integers summing to 2^24, so q sums to exactly one (the
/// verifier requires it); the drawn token keeps at least one unit. A token
/// outside the candidates (none expected) proposes as a point mass.
MtpProposal DFlashProposal(std::span<const tokenization::TokenId> ids,
                           std::span<const float> probabilities,
                           sampling::TokenId token, std::uint32_t vocab) {
  MtpProposal proposal;
  proposal.token = token;
  double total = 0.0;
  std::size_t drawn = kMtpCandidates;
  for (std::size_t j = 0; j < ids.size() && proposal.size < kMtpCandidates;
       ++j) {
    if (!(probabilities[j] > 0.0F) ||
        static_cast<std::uint32_t>(ids[j]) >= vocab)
      continue;
    const auto id = static_cast<sampling::TokenId>(ids[j]);
    if (std::find(proposal.ids.begin(), proposal.ids.begin() + proposal.size,
                  id) != proposal.ids.begin() + proposal.size)
      continue;
    if (id == token)
      drawn = proposal.size;
    proposal.ids[proposal.size] = id;
    proposal.probabilities[proposal.size] = probabilities[j];
    total += probabilities[j];
    ++proposal.size;
  }
  if (drawn == kMtpCandidates || !(total > 0.0)) {
    proposal.ids[0] = token;
    proposal.probabilities[0] = 1.0F;
    proposal.size = 1;
    proposal.probability = 1.0F;
    return proposal;
  }
  constexpr std::uint32_t kUnits = 1U << 24;
  std::array<std::uint32_t, kMtpCandidates> mass{};
  std::uint32_t sum = 0;
  std::size_t largest = 0;
  for (std::size_t j = 0; j < proposal.size; ++j) {
    mass[j] = static_cast<std::uint32_t>(
        std::floor(proposal.probabilities[j] / total * kUnits));
    if (j == drawn)
      mass[j] = std::max(mass[j], 1U);
    sum += mass[j];
    if (mass[j] > mass[largest])
      largest = j;
  }
  // Floors leave at most one unit per candidate; the drawn token's minimum
  // can add one. The largest entry absorbs the difference.
  mass[largest] = mass[largest] + kUnits - sum;
  for (std::size_t j = 0; j < proposal.size; ++j)
    proposal.probabilities[j] = static_cast<float>(mass[j]) / kUnits;
  proposal.probability = proposal.probabilities[drawn];
  return proposal;
}

}  // namespace

bool Session::ProposalWork::ProposeDFlash(
    std::span<const DecodeRequest> requests, std::span<PendingDecode> pending,
    std::string* error_msg) {
  struct Lane {
    std::size_t index;
    std::vector<float> uniforms;
  };
  std::vector<Lane> lanes;
  std::vector<hip::QwenDFlashBlockRequest> blocks;
  lanes.reserve(requests.size());
  blocks.reserve(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& p = pending[i];
    auto* executor = requests[i].session->dflash_.get();
    if (!executor || !p.speculative || p.lookup)
      continue;
    const auto drafts = static_cast<std::uint32_t>(p.width - 1);
    const auto anchor = static_cast<tokenization::TokenId>(p.chain.front());
    auto& draws = lanes.emplace_back(Lane{i, {}}).uniforms;
    if (p.sampled) {
      auto rng = p.draft_rng;
      draws.reserve(drafts);
      for (std::uint32_t j = 0; j < drafts; ++j)
        draws.push_back(static_cast<float>(sampling::Uniform(&rng)));
    }
    blocks.push_back(
        {.executor = executor,
         .anchor = anchor,
         .position = p.base,
         .draft_count = drafts,
         .temperature =
             p.sampled ? requests[i].sampler->config().temperature : 0.0F,
         .uniforms = draws,
         .trace = {},
         .sampler = &*p.draft_sampler});
  }
  if (blocks.empty())
    return true;
  try {
    const auto proposals =
        hip::QwenDFlashGpuExecutor::ForwardBlockBatch(blocks);
    for (std::size_t j = 0; j < lanes.size(); ++j) {
      const auto i = lanes[j].index;
      const auto& request = requests[i];
      auto* error = request.outcome ? &request.outcome->error : error_msg;
      if (!FinishDFlash(request, &pending[i], proposals[j], error)) {
        if (!request.outcome)
          return false;
        pending[i] = {};
      }
    }
    return true;
  } catch (const std::exception& exception) {
    AssignError(error_msg, exception.what());
    return false;
  }
}

bool Session::ProposalWork::FinishDFlash(
    const DecodeRequest& request, PendingDecode* pending,
    const core::speculative::DraftProposal& proposal, std::string* error_msg) {
  auto& session = *request.session;
  const bool sampled = pending->sampled;
  const auto& tokens = proposal.tokens;
  const auto& ids = proposal.candidate_ids;
  const auto& probabilities = proposal.candidate_probabilities;
  const auto logical = session.model_->config().GenerationVocabSize();
  const std::size_t top_k =
      session.dflash_->GetModel().GetDFlashConfig().selector_top_k;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const auto token = static_cast<std::int32_t>(tokens[i]);
    if (token < 0 || static_cast<std::uint32_t>(token) >= logical)
      break;
    pending->chain.push_back(token);
    if (sampled) {
      if (ids.size() < (i + 1) * top_k || probabilities.size() < ids.size()) {
        AssignError(error_msg, "DFlash-2 returned too few candidates");
        return false;
      }
      pending->proposals.push_back(DFlashProposal(
          std::span<const tokenization::TokenId>(ids).subspan(i * top_k, top_k),
          std::span<const float>(probabilities).subspan(i * top_k, top_k),
          static_cast<sampling::TokenId>(token), logical));
    }
    if (request.stop_at_eos && session.model_->IsStopToken(token))
      break;
  }
  pending->width = pending->chain.size();
  pending->speculative = pending->width >= 2;
  return true;
}

bool Session::DecodeStep(std::size_t max_tokens,
                         sampling::SamplerState& sampler, DecodeResult* result,
                         std::string* error_msg, bool stop_at_eos,
                         std::uint32_t occupancy, std::uint32_t residents) {
  (void)model_->ReleaseWidePasses();  // as in Evaluate
  const ExecutionScope execution(continuation_hooks_);
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  ApplyDynamicAbliteration();
  valid_ = false;
  bool attempted_wide = false;
  const DecodeRequest request{this, max_tokens, &sampler, result, stop_at_eos};
  PendingDecode proposal;
  MtpDraftProvider<DecodeRequest, PendingDecode, ProposalWork> provider{
      std::span(&proposal, 1), error_msg, occupancy, residents};
  const auto verify = [&](PendingDecode& pending) {
    if (pending.chain.empty()) {
      valid_ = true;
      return true;
    }
    float* logits = !pending.speculative       ? logits_.data()
                    : pending.gpu_verification ? nullptr
                                               : verify_logits_.data();
    auto& exec = *model_->executor_;
    const auto finish = [&] {
      const bool ok = core::speculative::VerificationLoop::CommitPrefix(
          [&] { return ResolveDecode(request, pending, error_msg); },
          [&](auto keep) {
            return RetainTarget(pending, keep, error_msg) &&
                   InjectDFlash(pending.base, pending.tap_row, keep, error_msg);
          },
          [&](auto keep) {
            return PublishDecode(request, pending, keep, error_msg);
          });
      return valid_ = ok;
    };
    if (pending.chain.size() > exec.max_speculative()) {
      // A wide copy (ProposeOne).
      if (!pending.gpu_verification)
        verify_logits_.resize(std::max(
            verify_logits_.size(), pending.chain.size() * model_->VocabSize()));
      attempted_wide = true;
      if (!exec.ForwardWide(*session_, pending.chain, error_msg))
        return false;
      struct ReleaseWide {
        rocm::Executor& executor;
        rocm::Session& session;
        ~ReleaseWide() { executor.AbandonWide(session); }
      } release{exec, *session_};
      if (!exec.SelectBatchLogits(
              0, static_cast<std::uint32_t>(pending.chain.size()),
              pending.gpu_verification ? nullptr : verify_logits_.data(),
              error_msg))
        return false;
      return finish();
    } else if (!exec.Forward(
                   *session_, pending.chain, pending.chain.size(), logits,
                   pending.speculative ? rocm::Executor::ForwardMode::kVerify
                                       : rocm::Executor::ForwardMode::kDecode,
                   error_msg)) {
      return false;
    }
    return finish();
  };
  const auto context = Position();
  const auto cycle_start = std::chrono::steady_clock::now();
  const bool ok = core::speculative::VerificationLoop::RunPrepared(
      provider, request, verify,
      [&] { return attempted_wide && session_->WidePassUndone(); });
  // A serial step is a one-row cohort cycle only when no other session is
  // resident: beside others (long proposals, a retried batch member, a
  // one-session group) its catch-up may belong to another chain.
  const MtpCycleLane lane{
      .completed = ok && valid_ && !proposal.chain.empty(),
      .mtp = MtpEnabled() && !dflash_length_,
      .lookup = proposal.lookup,
      .drafts = proposal.speculative && !proposal.chain.empty()
                    ? static_cast<std::uint32_t>(proposal.chain.size() - 1)
                    : 0U,
      .kind = proposal.pricing.kind};
  auto& costs = *model_->cycle_costs_;
  if (const auto sample = MtpCycleMeasures(std::span(&lane, 1), std::nullopt,
                                           occupancy > 1 || residents > 1))
    costs.Observe(1, context, sample->drafts,
                  std::chrono::duration<float, std::milli>(
                      std::chrono::steady_clock::now() - cycle_start)
                      .count(),
                  sample->kind);
  else
    costs.SkipCycle();
  return ok;
}

template<class Request>
bool Session::RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg) {
  constexpr auto kSessions = rocm::kBatchSessions;
  if (requests.empty() || requests.size() > kSessions) {
    AssignError(error_msg, "batch must contain 1..8 sessions");
    return false;
  }
  const auto cohort = static_cast<std::uint32_t>(requests.size());
  std::array<BatchOutcome, kSessions> outcomes{};
  std::array<std::uint64_t, kSessions> epochs{};
  std::array<sampling::SamplerState::DrawState, kSessions> draws{};
  std::array<speculative::PromptLookup<>::State, kSessions> lookup_states{};
  std::vector<Request> active;
  active.reserve(requests.size());
  // Every session whose BeforeExecution succeeded may have batch work
  // submitted; mark the end of it once the batch and its retries return.
  struct AfterBatch {
    std::span<const Request> requests;
    std::array<bool, kSessions> executed{};
    ~AfterBatch() {
      for (std::size_t i = 0; i < requests.size(); ++i)
        if (executed[i])
          requests[i].session->continuation_hooks_->AfterExecution();
    }
  } after_batch{requests};
  Model* model = nullptr;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (r.session)
      epochs[i] = r.session->session_->MutationEpoch();
    bool valid = r.session && r.session->valid_;
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      valid = valid && r.sampler && r.result && r.max_tokens > 0 &&
              !r.session->tokens_.empty();
    } else {
      valid = valid && r.token >= 0 &&
              static_cast<std::uint32_t>(r.token) <
                  r.session->model_->VocabSize() &&
              r.session->Position() < r.session->ContextSize();
    }
    for (std::size_t j = 0; j < requests.size(); ++j) {
      if (i == j)
        continue;
      valid = valid && r.session != requests[j].session;
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        valid = valid && r.sampler != requests[j].sampler &&
                r.result != requests[j].result;
    }
    if (valid && model && r.session->model_.get() != model)
      valid = false;
    if (!valid) {
      outcome.error = "invalid or non-independent batch request";
      continue;
    }
    try {
      if (r.session->continuation_hooks_) {
        r.session->continuation_hooks_->BeforeExecution();
        after_batch.executed[i] = true;
      }
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
      continue;
    }
    if (!r.session->session_->CheckCancellation(&outcome.error))
      continue;
    model = r.session->model_.get();
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      draws[i] = r.sampler->SaveDrawState();
      lookup_states[i] = r.session->lookup_.Save();
    }
    // Map every row a batched cycle can write before any MTP work changes a
    // peer's mutation epoch: a peer whose epoch changed is not retried, so a
    // shared-pool exhaustion found later (ForwardBatch) failed every MTP peer
    // of the cohort. A batched decode writes at most ProposeOne's cap rows
    // for either draft provider, including copied proposals. A session
    // that cannot map them stays out of the batch, untouched, and is retried
    // alone below, where it maps only the rows its cycle uses.
    try {
      std::size_t rows = 1;
      if constexpr (std::is_same_v<Request, DecodeRequest>) {
        const std::size_t cap = std::min<std::size_t>(
            {r.max_tokens, r.session->ContextSize() - r.session->Position(),
             r.session->model_->executor_->max_speculative()});
        rows = r.session->MtpEnabled() || r.session->dflash_
                   ? cap
                   : std::min<std::size_t>(cap, 1);
      }
      r.session->session_->EnsureKvRows(r.session->Position() +
                                        static_cast<std::uint32_t>(rows));
    } catch (const std::exception&) {
      continue;
    }
    auto copy = r;
    copy.outcome = &outcome;
    active.push_back(copy);
  }
  // A plain trunk keeps its original base arithmetic beside an adapted
  // trunk. Head-only adapters use the plain trunk and still batch together.
  std::span<Request> pending = active;
  while (!pending.empty()) {
    const bool body_terms = pending.front().session->session_->HasBodyTerms();
    const auto end = std::ranges::find_if(pending, [&](const Request& r) {
      return r.session->session_->HasBodyTerms() != body_terms;
    });
    const auto group = pending.first(end - pending.begin());
    pending = pending.subspan(group.size());
    std::string shared_error;
    try {
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        DecodeGroup(group, &shared_error, cohort);
      else
        (void)EvaluateBatchImpl(group, &shared_error);
    } catch (const std::exception& exception) {
      shared_error = exception.what();
    }
    if (!shared_error.empty())
      for (const auto& r : group) {
        const auto index =
            static_cast<std::size_t>(r.outcome - outcomes.data());
        if (!r.outcome->completed && r.outcome->error.empty() &&
            r.session->session_->MutationEpoch() != epochs[index])
          r.outcome->error = shared_error;
      }
  }
  return core::speculative::VerificationLoop::RecoverBatch(
      requests, outcomes,
      [&](std::size_t i) {
        const auto& s = *requests[i].session->session_;
        return std::pair{s.Cancelled(), s.MutationEpoch() == epochs[i]};
      },
      [&](std::size_t i) {
        const auto& r = requests[i];
        r.session->valid_ = true;
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          r.sampler->RestoreDrawState(draws[i]);
          r.session->lookup_.Restore(lookup_states[i]);
        }
      },
      [&](std::size_t i, std::string* error) {
        const auto& r = requests[i];
        if constexpr (std::is_same_v<Request, DecodeRequest>)
          return r.session->DecodeStep(r.max_tokens, *r.sampler, r.result,
                                       error, r.stop_at_eos, 1, cohort);
        else
          return r.session->Evaluate(r.token, error);
      },
      [&](std::size_t i, BatchOutcome& o) {
        const auto& r = requests[i];
        if (o.completed ||
            (r.session && r.session->session_->MutationEpoch() != epochs[i]))
          r.session->valid_ = o.completed;
        if (r.outcome)
          *r.outcome = std::move(o);
      },
      error_msg);
}

bool Session::DecodeBatch(std::span<const DecodeRequest> requests,
                          std::string* error_msg) {
  if (!requests.empty())  // as in Evaluate
    (void)requests.front().session->model_->ReleaseWidePasses();
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::EvaluateBatch(std::span<const AdvanceRequest> requests,
                            std::string* error_msg) {
  if (!requests.empty())  // as in Evaluate
    (void)requests.front().session->model_->ReleaseWidePasses();
  return RunIsolatedBatch(requests, error_msg);
}

std::optional<std::span<Session::PendingDecode>>
Session::ProposalWork::ProposeBatch(
    std::span<const DecodeRequest> requests) const {
  auto& exec = *requests.front().session->model_->executor_;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    try {
      if (!ProposeOne(r, &pending[i], &r.outcome->error, true, batch_drafts,
                      static_cast<std::uint32_t>(requests.size())))
        pending[i] = {};
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      pending[i] = {};
    }
  }
  if (requests.front().session->model_->HasDFlash()) {
    if (!ProposeDFlash(requests, pending, error_msg))
      return std::nullopt;
    return pending;
  }
  std::vector<AdvanceRequest> catchup;
  std::vector<std::uint8_t> propose;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty()) {
      catchup.push_back({requests[i].session, pending[i].chain.front()});
      propose.push_back(pending[i].speculative &&
                        pending[i].chain.size() < pending[i].width);
    }
  }
  // Token-only greedy drafts of one width and one body cohort (equal
  // HasBodyTerms, as SubmitMtpBatch would pack them) need nothing from the host
  // between depths: the next body reads the previous head's argmax on the
  // device (Executor::MtpGreedyChain), and the stop, copy and width checks
  // below replay on the host after the chain exactly as between depths.
  // Rows a stopped or copying lane drafts past its end are discarded; its
  // draft position rewinds to the anchor when the cycle publishes.
  std::vector<rocm::Executor::MtpHeadItem> chain_heads;
  std::vector<std::size_t> chain_lanes;
  bool device_chain = true;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& p = pending[i];
    if (requests[i].session->session_->Cancelled() || !p.speculative ||
        p.chain.size() >= p.width)
      continue;
    device_chain = device_chain && !p.sampled && !p.scaled_greedy &&
                   p.chain.size() == 1 &&
                   (chain_lanes.empty() ||
                    (p.width == pending[chain_lanes.front()].width &&
                     requests[i].session->session_->HasBodyTerms() ==
                         chain_heads.front().session->HasBodyTerms()));
    chain_heads.push_back(
        {requests[i].session->session_.get(),
         {.token = &p.draft, .draft_subset = p.draft_subset}});
    chain_lanes.push_back(i);
  }
  device_chain = device_chain && chain_lanes.size() >= 2;
  std::vector<std::vector<std::int32_t>> replays;
  std::vector<rocm::Executor::MtpBatchItem> catch_up;
  if (!CatchUpItems(catchup, propose, &replays, &catch_up, error_msg))
    return std::nullopt;
  // The chain also queues the catch-up when it is one packed proposing
  // cohort (SubmitMtpBatch would run it alone); otherwise it runs first.
  const bool fold_catch_up =
      device_chain && catch_up.size() >= 2 &&
      std::ranges::none_of(catch_up, [&](const auto& item) {
        return item.kv_only || item.hidden_row < 0 ||
               item.session->HasBodyTerms() !=
                   chain_heads.front().session->HasBodyTerms();
      });
  if (!fold_catch_up && !catch_up.empty() &&
      !exec.SubmitMtpBatch(catch_up, error_msg))
    return std::nullopt;
  if (device_chain) {
    const auto depth =
        static_cast<std::uint32_t>(pending[chain_lanes.front()].width - 1);
    std::vector<std::int32_t> drafts(std::size_t{depth} * chain_lanes.size());
    if (!exec.MtpGreedyChain(
            chain_heads,
            fold_catch_up
                ? std::span<const rocm::Executor::MtpBatchItem>(catch_up)
                : std::span<const rocm::Executor::MtpBatchItem>{},
            depth, drafts, error_msg))
      return std::nullopt;
    for (std::size_t j = 0; j < chain_lanes.size(); ++j) {
      const auto& r = requests[chain_lanes[j]];
      auto& p = pending[chain_lanes[j]];
      auto& session = *r.session;
      if (session.session_->Cancelled())
        continue;
      std::size_t depth_index = 0;
      (void)ProposeMtpChain(
          p, [] { return MtpConfidenceRule::Decision{true, true}; },
          [&] {
            p.draft = drafts[depth_index * chain_lanes.size() + j];
            AppendDraft(p);
          },
          [&] {
            return r.stop_at_eos && session.model_->IsStopToken(p.chain.back());
          },
          [&] { return AppendLookup(session, p, r.stop_at_eos); },
          [&] {
            ++depth_index;
            return true;
          });
    }
  }
  // Each round shares predictor projections across ready sessions.
  // Attention state, proposal distributions and RNG streams stay private.
  for (;;) {
    std::vector<rocm::Executor::MtpHeadItem> heads;
    std::vector<rocm::Executor::MtpBatchItem> bodies;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (!requests[i].session->session_->Cancelled() && p.speculative &&
          p.chain.size() < p.width) {
        heads.push_back(
            {requests[i].session->session_.get(),
             {.token = p.sampled ? nullptr : &p.draft,
              .candidates =
                  p.sampled || p.scaled_greedy ? &p.candidates : nullptr,
              .draft_subset = p.draft_subset}});
      }
    }
    if (heads.empty())
      break;
    if (!exec.MtpHeads(heads, error_msg))
      return std::nullopt;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (requests[i].session->session_->Cancelled() || !p.speculative ||
          p.chain.size() >= p.width)
        continue;
      AppendDraft(p);
      auto& session = *requests[i].session;
      if (requests[i].stop_at_eos &&
          session.model_->IsStopToken(p.chain.back())) {
        p.width = p.chain.size();
        continue;
      }
      if (AppendLookup(session, p, requests[i].stop_at_eos))
        continue;
      if (p.chain.size() < p.width)
        bodies.push_back({requests[i].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
    }
    if (!bodies.empty() && !exec.SubmitMtpBatch(bodies, error_msg))
      return std::nullopt;
  }
  // In an all-greedy cohort, full copies can widen verification far beyond
  // the neural planner's chosen shape and delay peers producing new text.
  // Keep full width when every active row copies. In a mixed cohort, bound
  // copies to half the verifier, or the already planned width if larger.
  // Only copied suffixes are trimmed; sampled proposal/RNG streams are fixed.
  const bool mixed_lookup =
      batch_drafts && std::ranges::any_of(pending, [](const auto& p) {
        return !p.chain.empty() && p.lookup == 0;
      });
  if (mixed_lookup) {
    for (auto& p : pending) {
      if (p.lookup == 0)
        continue;
      const auto cap = core::speculative::WidthPolicy::MixedCopyRows(
          *batch_drafts, p.lookup_cap);
      if (p.chain.size() > cap) {
        p.lookup -= static_cast<std::uint32_t>(p.chain.size() - cap);
        p.chain.resize(cap);
        p.width = cap;
      }
    }
  }
  return pending;
}

namespace {

// Opt-in attribution of one concurrent decode cycle, on the dispatch
// telemetry log (GUFO_DISPATCH_TELEMETRY): host synchronizations, chosen
// width, occupancy and the draft, verify and resolve times. Off, a cycle
// pays one cached flag check. On, the cycle also waits for the stream at
// its start and end, and the executor skips its HIP graphs while the cycle
// is measured: times are attribution, not production speed.
class CycleTelemetry {
public:
  explicit CycleTelemetry(rocm::Executor& exec)
      : exec_(exec),
        active_(hip::detail::DispatchTelemetryEnabled() &&
                exec.BeginMtpCycleDiagnostics(nullptr, false)) {}
  CycleTelemetry(const CycleTelemetry&) = delete;
  CycleTelemetry& operator=(const CycleTelemetry&) = delete;
  ~CycleTelemetry() {
    rocm::Executor::MtpCycleDiagnostics unused;
    if (active_)
      (void)exec_.EndMtpCycleDiagnostics(0, 0, &unused, nullptr);
  }
  [[nodiscard]] bool active() const noexcept { return active_; }
  void Emit(std::size_t occupancy, std::uint32_t residents,
            std::optional<std::uint32_t> planned, std::uint64_t committed,
            std::uint64_t drafted) {
    if (!active_)
      return;
    active_ = false;
    rocm::Executor::MtpCycleDiagnostics d;
    if (!exec_.EndMtpCycleDiagnostics(committed, drafted, &d, nullptr))
      return;
    hip::detail::EmitDispatchTelemetry(
        "mtp_cycle", [&](std::ostringstream& output) {
          output << ",\"occupancy\":" << occupancy
                 << ",\"residents\":" << residents << ",\"plannedDrafts\":"
                 << (planned ? static_cast<std::int64_t>(*planned) : -1)
                 << ",\"drafted\":" << d.drafts
                 << ",\"committed\":" << d.committed_tokens
                 << ",\"verifyRows\":" << d.verify_rows
                 << ",\"hostSyncs\":" << d.host_syncs
                 << ",\"draftMs\":" << d.draft_ms + d.head_ms + d.catch_up_ms
                 << ",\"verifyMs\":" << d.target_ms
                 << ",\"resolveMs\":" << d.resolve_ms
                 << ",\"wallMs\":" << d.wall_ms;
        });
  }

private:
  rocm::Executor& exec_;
  bool active_;
};

}  // namespace

void Session::DecodeGroup(std::span<DecodeRequest> group,
                          std::string* error_msg, std::uint32_t residents) {
  const auto& model = *group.front().session->model_;
  constexpr std::size_t tile = rocm::kDecodeRows;
  static_assert(rocm::kBatchSessions <= tile);
  const auto drafts = [](const auto& r) {
    return r.session->MtpEnabled() || r.session->dflash_;
  };
  if (group.size() == 1 ||
      model.options_.width_mode == core::speculative::WidthMode::kFixed ||
      model.executor_->max_speculative() > tile ||
      std::ranges::any_of(group, [](const auto& r) {
        return r.sampler->config().uses_random_sampling();
      })) {
    (void)DecodeBatchImpl(group, error_msg, residents);
    return;
  }
  const auto drafters =
      static_cast<std::size_t>(std::ranges::count_if(group, drafts));
  if (!drafters) {
    (void)DecodeBatchImpl(group, error_msg, residents);
    return;
  }
  // Greedy verification keeps the arithmetic of a single decode tile.
  // Budget the entire chain before proposal so copies fit the same tile.
  // A sampled block keeps its request-local width and draws.
  const auto spare = tile - group.size();
  const bool crowded = drafters > spare;
  if (crowded && spare && model.HasMtp()) {
    // Grant the few spare rows to the longest-waiting eligible lanes.
    // Only committed passes advance this request-local count. The order
    // of arrivals, ordinary lanes and acceptance do not starve a peer.
    std::array<std::uint32_t, rocm::kBatchSessions> wait{};
    for (std::size_t i = 0; i < group.size(); ++i) {
      auto& r = group[i];
      const auto& s = *r.session;
      if (s.MtpEnabled() && r.max_tokens > 1 &&
          s.ContextSize() - s.Position() > 1)
        wait[i] = s.spare_wait_ + 1;
      r.max_tokens = 1;
    }
    for (std::size_t i = 0; i < spare; ++i) {
      auto next = std::ranges::max_element(wait);
      if (!*next)
        break;
      group[next - wait.begin()].max_tokens = 2;
      *next = 0;
    }
    (void)DecodeBatchImpl(group, error_msg, residents, true);
    for (std::size_t i = 0; i < group.size(); ++i)
      if (group[i].outcome->completed)
        group[i].session->spare_wait_ = wait[i];
    return;
  }
  // At high occupancy even one proposal per lane needs another weight
  // read. Probe in balanced groups. A rejected probe defers the extra pass
  // while all anchors fit together. Only committed trials affect backoff.
  const bool split =
      crowded && std::ranges::all_of(group, [&](const auto& r) {
        const auto& s = *r.session;
        if (!drafts(r))
          return true;
        return !s.split_backoff_.skip && r.max_tokens > 1 &&
               s.ContextSize() - s.Position() > 1 &&
               (!s.dflash_ ||
                s.dflash_->GetInjectedContextLength() == s.Position());
      });
  const auto budget = split ? 2U : 1 + spare / drafters;
  for (auto& r : group)
    r.max_tokens = std::min<std::size_t>(r.max_tokens, budget);
  const auto lanes = split ? tile / 2 : tile;
  for (auto rest = group; !rest.empty();) {
    const auto passes = (rest.size() + lanes - 1) / lanes;
    const auto count = (rest.size() + passes - 1) / passes;
    if (!DecodeBatchImpl(rest.first(count), error_msg, residents, split))
      break;
    rest = rest.subspan(count);
  }
  if (crowded) {
    for (const auto& r : group) {
      if (!drafts(r) || !r.outcome->completed || r.result->stop)
        continue;
      auto& pause = r.session->split_backoff_;
      // At full occupancy even perfect one-token MTP probes only fill
      // two tiles with two passes. Amortize the extra draft work while
      // continuing to probe as the group changes.
      if (split)
        pause.Observe(r.session->MtpEnabled() || r.result->tokens.size() == 1,
                      tile);
      else
        (void)pause.Ready();
    }
  }
}

bool Session::DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg, std::uint32_t residents,
                              bool one_draft) {
  auto& exec = *requests.front().session->model_->executor_;
  if (requests.size() == 1 || exec.max_speculative() > rocm::kDecodeRows) {
    // Long proposals use the per-session verifier and its full rollback
    // table. Packed sessions share one short tile per request.
    bool completed = true;
    for (const auto& r : requests) {
      r.outcome->completed = r.session->DecodeStep(
          r.max_tokens, *r.sampler, r.result, &r.outcome->error, r.stop_at_eos,
          requests.size(), residents);
      completed &= r.outcome->completed;
    }
    return completed;
  }
  // Before any of this cycle's trunk work, as DecodeStep does.
  for (const auto& r : requests)
    r.session->ApplyDynamicAbliteration();
  std::optional<std::uint32_t> batch_drafts;
  std::uint32_t batch_context = 0;
  for (const auto& r : requests)
    batch_context = std::max(batch_context, r.session->Position());
  auto& model = *requests.front().session->model_;
  auto& cycle_costs = *model.cycle_costs_;
  const auto sampled = [](const auto& r) {
    return r.sampler->config().uses_random_sampling();
  };
  // A one-row anchor budget contributes no draft, and must not suppress
  // a peer's allocated row through the joint minimum budget.
  if (one_draft && model.HasMtp()) {
    batch_drafts = 1U;
  } else if (std::ranges::all_of(
                 requests,
                 [](const auto& r) { return r.session->MtpEnabled(); }) &&
             std::ranges::none_of(requests, sampled)) {
    std::array<MtpBatchController::Row, rocm::kBatchSessions> rows{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      const auto cap = std::min<std::size_t>(
          r.max_tokens, r.session->ContextSize() - r.session->Position());
      rows[i] = {&r.session->draft_length_,
                 static_cast<std::uint32_t>(
                     std::min<std::size_t>(cap, exec.max_speculative())) -
                     (cap != 0)};
    }
    batch_drafts = model.batch_policy_->Choose(
        std::span(rows).first(requests.size()), batch_context);
  }
  CycleTelemetry telemetry(exec);
  const auto cycle_start = std::chrono::steady_clock::now();
  // Every exit that records no sample (a failed pass, a failed or partial
  // lane, copies, mixed widths) makes the next cycle a transition.
  bool measured_cycle = false;
  std::vector<PendingDecode> proposals(requests.size());
  MtpDraftProvider<DecodeRequest, PendingDecode, ProposalWork> provider{
      proposals, error_msg,    static_cast<std::uint32_t>(requests.size()),
      residents, batch_drafts, requests};
  const auto verify_pass = [&](std::size_t first,
                               std::span<PendingDecode> pending,
                               const auto& layout) {
    const auto pass = requests.subspan(first, pending.size());
    const auto offset = [&](std::size_t i) {
      return static_cast<std::uint32_t>(layout.First(first + i) -
                                        layout.First(first));
    };
    std::vector<rocm::Executor::LaneRequest> items;
    for (std::size_t i = 0; i < pass.size(); ++i) {
      const auto& r = pass[i];
      if (layout.Count(first + i) != 0) {
        items.push_back({.session = r.session->session_.get(),
                         .tokens = pending[i].chain,
                         .targets = {},
                         .selected = pending[i].chain.size(),
                         .provisional = pending[i].speculative});
      }
    }
    if (!items.empty() && !exec.ForwardBatch(items, error_msg))
      return false;
    // Every session's predictions, candidates or host rows come back in
    // one readback; each session then resolves on the host as it would
    // alone (ResolveDecode).
    std::vector<rocm::BatchReadback> reads;
    std::vector<std::size_t> readers;
    for (std::size_t i = 0; i < pass.size(); ++i) {
      const auto& r = pass[i];
      if (layout.Count(first + i) == 0 || pending[i].chain.empty() ||
          !r.outcome->error.empty() || r.session->session_->Cancelled())
        continue;
      try {
        reads.push_back(r.session->PrepareResolve(r, pending[i], offset(i)));
        readers.push_back(i);
      } catch (const std::exception& e) {
        r.outcome->error = e.what();
      }
    }
    // One shared readback; a failure fails only the lanes that fail alone
    // (ReadLanes).
    std::vector<std::string> read_errors(reads.size());
    ReadLanes(
        std::span<const rocm::BatchReadback>(reads),
        [&](std::span<const rocm::BatchReadback> lanes, std::string* error) {
          return exec.ReadBatch(lanes, error);
        },
        std::span(read_errors));
    for (std::size_t j = 0; j < reads.size(); ++j)
      if (!read_errors[j].empty())
        pass[readers[j]].outcome->error = std::move(read_errors[j]);
    std::vector<std::size_t> keeps(pass.size());
    auto failure = [&](std::size_t i, std::exception_ptr err) {
      try {
        std::rethrow_exception(err);
      } catch (const std::exception& e) {
        pass[i].outcome->error = e.what();
      }
    };
    using Loop = core::speculative::VerificationLoop;
    const auto retain = [&](std::size_t i, std::size_t count) {
      const auto& r = pass[i];
      const auto& p = pending[i];
      return (!p.device_logits ||
              exec.SelectBatchLogits(p.tap_row, p.chain.size(), nullptr,
                                     &r.outcome->error)) &&
             r.session->RetainTarget(p, count, &r.outcome->error);
    };
    Loop::CommitBatch(
        keeps,
        [&](auto visit) {
          for (std::size_t i = 0; i < pass.size(); ++i)
            visit(i);
        },
        [&](std::size_t i) -> std::size_t {
          auto& p = pending[i];
          const auto& r = pass[i];
          auto& session = *r.session;
          const auto row_offset = offset(i);
          pending[i].tap_row = row_offset;
          if (!r.outcome->error.empty())
            return 0;
          if (session.session_->Cancelled()) {
            r.outcome->error = "generation cancelled";
            return 0;
          }
          if (p.chain.empty()) {
            r.outcome->completed = true;
            return 0;
          }
          float* logits = p.prepared           ? nullptr
                          : !p.speculative     ? session.logits_.data()
                          : p.gpu_verification ? nullptr
                                               : session.verify_logits_.data();
          return exec.SelectBatchLogits(row_offset, p.chain.size(), logits,
                                        &r.outcome->error)
                     ? session.ResolveDecode(r, p, &r.outcome->error)
                     : 0;
        },
        [&](std::span<const std::size_t> counts) {
          Loop::RetainEach(keeps, retain, failure);
          if (!model.HasDFlash())
            return;
          // Taps span the full packed target pass. Gather only the
          // retained prefixes and project them before publishing any
          // lane. A rejected suffix must never enter the draft cache.
          std::array<hip::QwenDFlashContextRequest, rocm::kBatchSessions>
              contexts;
          std::size_t used = 0;
          for (std::size_t i = 0; i < pass.size(); ++i) {
            auto* draft = pass[i].session->dflash_.get();
            if (!draft || !counts[i])
              continue;
            const auto& p = pending[i];
            const auto width = draft->GetTargetFeaturesSize();
            if (exec.DFlashTapFirstRow() ||
                p.tap_row + counts[i] > exec.DFlashTapRows()) {
              keeps[i] = 0;
              pass[i].outcome->error = "DFlash-2 batch is missing target rows";
              continue;
            }
            contexts[used++] = {
                draft,
                {exec.DFlashTaps() + std::size_t{p.tap_row} * width,
                 counts[i] * width},
                p.base,
                {}};
          }
          if (!used)
            return;
          try {
            hip::QwenDFlashGpuExecutor::InjectTargetContextBatch(
                std::span(contexts).first(used),
                hip::QwenDFlashContextRequest::Source::kSharedDevice);
          } catch (...) {
            // Retained AR peers have no draft cache and can still publish.
            const auto error = std::current_exception();
            for (std::size_t i = 0; i < pass.size(); ++i)
              if (counts[i] && pass[i].session->dflash_) {
                keeps[i] = 0;
                failure(i, error);
              }
          }
        },
        [&](std::size_t i, std::size_t keep) {
          const auto& r = pass[i];
          r.outcome->completed =
              r.session->PublishDecode(r, pending[i], keep, &r.outcome->error);
          if (r.outcome->completed)
            r.result->physical_width = items.size();
        },
        failure);
    std::array<MtpCycleLane, rocm::kBatchSessions> lanes{};
    for (std::size_t i = 0; i < pass.size(); ++i) {
      const auto& p = pending[i];
      const auto& session = *pass[i].session;
      lanes[i] = {.completed = layout.Count(first + i) != 0 &&
                               pass[i].outcome->completed,
                  .mtp = session.MtpEnabled() && !session.dflash_length_,
                  .lookup = p.lookup,
                  .drafts = p.speculative && !p.chain.empty()
                                ? static_cast<std::uint32_t>(p.chain.size() - 1)
                                : 0U,
                  .kind = p.pricing.kind};
    }
    if (const auto sample =
            MtpCycleMeasures(std::span(lanes).first(pass.size()), batch_drafts,
                             residents > pass.size())) {
      cycle_costs.Observe(pass.size(), batch_context, sample->drafts,
                          std::chrono::duration<float, std::milli>(
                              std::chrono::steady_clock::now() - cycle_start)
                              .count(),
                          sample->kind);
      measured_cycle = true;
    }
    return true;
  };
  const auto verify = [&](std::span<PendingDecode> pending,
                          const auto& layout) {
    // A mixed or fixed-width group must keep the proposals it made at
    // the original occupancy. Split only the actual target rows, and
    // finish each pass before the next reuses its logits and tap buffer.
    constexpr auto tile = rocm::kDecodeRows;
    if (layout.Total() <= tile || std::ranges::all_of(requests, sampled))
      return verify_pass(0, pending, layout);
    for (std::size_t first = 0; first < pending.size();) {
      // Each short chain fits one tile. Longer chains use DecodeStep.
      auto end = first + 1;
      while (end < pending.size() &&
             layout.First(end + 1) - layout.First(first) <= tile)
        ++end;
      if (!verify_pass(first, pending.subspan(first, end - first), layout))
        return false;
      first = end;
    }
    return true;
  };
  const bool ran = core::speculative::VerificationLoop::RunPreparedBatch(
      provider, requests, verify);
  if (!measured_cycle)
    cycle_costs.SkipCycle();
  if (telemetry.active()) {
    std::uint64_t committed = 0, drafted = 0;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      if (requests[i].outcome->completed)
        committed += requests[i].result->tokens.size();
      if (proposals[i].speculative && !proposals[i].chain.empty())
        drafted += proposals[i].chain.size() - 1;
    }
    telemetry.Emit(requests.size(), residents, batch_drafts, committed,
                   drafted);
  }
  return ran;
}

bool Session::EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->Evaluate(r.token, &r.outcome->error);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  for (const auto& r : requests)
    r.session->ApplyDynamicAbliteration();
  if (!DraftCatchUpBatch(requests, error_msg))
    return false;
  std::vector<rocm::Executor::LaneRequest> items;
  for (const auto& r : requests) {
    items.push_back({.session = r.session->session_.get(),
                     .tokens = {&r.token, 1},
                     .targets = {},
                     .selected = 1});
  }
  if (!exec.ForwardBatch(items, error_msg)) {
    return false;
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    auto& outcome = *requests[i].outcome;
    if (session.session_->Cancelled()) {
      outcome.error = "generation cancelled";
      continue;
    }
    try {
      if (!exec.SelectBatchLogits(i, 1, session.logits_.data(), &outcome.error))
        continue;
      const auto position = static_cast<std::uint32_t>(session.tokens_.size());
      session.hidden_base_ = position;
      session.tokens_.push_back(requests[i].token);
      outcome.completed = session.InjectDFlash(
          position, static_cast<std::uint32_t>(i), 1, &outcome.error);
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
    }
  }
  return true;
}

}  // namespace gufo::models::qwen4exp
