// Inkling 2 Mini forward pass on HIP.
// As described in docs/internal/models/inkling-2-mini/FORWARD.md: 48 layer
// visits per token
// (24 physical layers, the core layers 6..17 applied three times), block
// attention residuals, loop message controllers, short convolutions,
// content-conditioned relative-bias attention with sinks, sigmoid-routed MoE
// and the softcapped LM head. F32 activations; weights stay in their file
// formats; KV is f16.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/state.hpp>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace gufo::mem {
class Region;
class SessionState;
class StatePages;
}  // namespace gufo::mem

#include "src/cache/adapter.hpp"
#include "src/core/adapt/lora_registry.hpp"
#include "src/core/text/capacities.hpp"
#include "src/core/text/decoder_submission.hpp"
#include "src/models/inkling2/config.hpp"
#include "src/models/inkling2/dense_precision.hpp"
#include "src/models/inkling2/dspark.hpp"
#include "src/models/inkling2/kvarn_layout.hpp"
#include "src/models/inkling2/weights.hpp"

namespace gufo::models::inkling2 {

class Engine;

/// HIP refuses (and invalidates) a graph capture when another thread issues a
/// copy on the legacy stream while it is open. Graph capture takes this gate
/// exclusively; every device call made by the cache or vision threads without
/// the engine mutex takes it shared (`std::shared_lock` on this mutex). Gufo's
/// own cache-thread HIP calls (pinned host registration) cannot be gated; if
/// one of them invalidates a capture, the decode path falls back to eager
/// execution for that context bucket and width (a failed capture is not
/// retried).
std::shared_mutex& CaptureGate();
struct StateMeta;

// ---- session/cache layer <-> engine
// ------------------------------------------
/// Installed on a Session by the cache adapter. Called on the host, inside
/// Forward, before an ubatch writes rows [first, end) (absolute positions) of
/// the session's state, so the cache can preserve checkpoints that borrow them.
/// Must not call Engine::Forward on the same session.
class SessionHooks {
public:
  virtual ~SessionHooks() = default;
  virtual void BeforeWrite(std::size_t first, std::size_t end) = 0;
};

/// Layered prefill request for one Forward call: split the pass into
/// `groups` groups of visits of similar cost and call `yield` between them. The
/// engine mutex is released and the transient activations are spilled around
/// `yield`, so it may run Forward on OTHER sessions.
struct PrefillYield {
  std::size_t groups = 1;
  std::function<void()> yield;
  /// Polled between visits (about 40 ms apart in a 4,096-token pass); when it
  /// returns true (or throws) Forward waits for the queued work and throws
  /// PrefillCancelled. The session is then mid-pass and must be reset.
  std::function<bool()> cancelled;
};

/// Thrown by Engine::Forward when PrefillYield::cancelled reports true.
struct PrefillCancelled : std::runtime_error {
  PrefillCancelled() : std::runtime_error("generation cancelled") {}
};
// ---- end session/cache layer
// -------------------------------------------------------------------------------

// ---- image rows
// --------------------------------------------------------------------------
/// Input rows that replace the embedding (token_embd + token_embd_norm) of
/// tokens [first, first+count) of one Forward call: `device` points to
/// [count][2304] floats on the device, used as they are (the image projector's
/// output is not normed). The ids at those positions are placeholders and only
/// need to be valid. Rows must stay valid until Forward returns.
struct InputRows {
  std::size_t first = 0;
  std::size_t count = 0;
  const float* device = nullptr;
};
// ---- end image rows
// -------------------------------------------------------------------------------

/// Per-sequence state: 48 visit slots of KV (8 global, 40 sliding-window rings)
/// and 48 slots of short-convolution history. Owned device memory.
class Session : private core::plan::DecoderFrontier {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] std::size_t position() const { return position_; }
  /// Logits (vocab_text floats, soft-capped) of the last evaluated token; empty
  /// before any.
  /// (Kept on the device after a greedy step and copied here when read.)
  [[nodiscard]] const std::vector<float>& logits() const;
  /// Whether there are logits (without copying them).
  [[nodiscard]] bool has_logits() const {
    return logits_stale_ || !logits_.empty();
  }
  [[nodiscard]] std::size_t allocated_bytes() const { return bytes_; }
  /// Before the model writes rows [first, end): backs rows [0, end) (plus a key
  /// tile) of every growing K/V region and makes the pages of the written rows
  /// private where a checkpoint shares them. Throws when that fails.
  /// KVarN sessions: also checks the pass against the tail (PlanKvarnWrites;
  /// `prefill` for a prompt chunk, else decode or verification rows), backs
  /// and makes private the record rows it quantizes, and moves the tail.
  /// (session_rows.cpp, as the rest of the row state below.)
  void BackRows(std::size_t first, std::size_t end, bool prefill);
  /// Backs rows [0, end) without touching shared pages.
  void EnsureRows(std::size_t end);
  /// Before a restore of rows [0, rows): stages every growing region's page
  /// table (mem::Region::BeginLoad); the loads fill it.
  void PrepareRestore(std::size_t rows);
  /// After the loads: puts the staged pages in place and settles the
  /// remapped addresses. False, with `error`, when that fails.
  [[nodiscard]] bool FinishRestore(std::string* error);
  void AbortRestore() noexcept;
  /// Unmaps every K/V page (a reset): pages a checkpoint keeps stay with it.
  void ReleaseRows() noexcept;
  /// Pages of the growing regions mapped now.
  [[nodiscard]] std::size_t mapped_pages() const;
  /// The declared state, allocated by the core (null before NewSession).
  [[nodiscard]] mem::SessionState* state() const { return state_.get(); }
  /// Storage of the global visits' K/V (the engine's).
  [[nodiscard]] KvType kv_type() const { return kv_; }
  /// The KVarN tail of the global visits (every visit writes the same
  /// positions); the reset tail for fp16.
  [[nodiscard]] const hip::KvarnTail& kvarn_tail() const { return kvarn_tail_; }
  /// The stacked LoRA adapters of the session's passes
  /// (Engine::ConfigureLora); null for none.
  [[nodiscard]] const std::shared_ptr<const adapt::SessionLoras>& lora() const {
    return lora_;
  }
  /// Rows backed past a frontier: one prefill key tile.
  static constexpr std::size_t kKvMarginRows = 64;

  // Model slot codecs and the CPU state backend.
  [[nodiscard]] bool Global(std::uint32_t visit) const;
  void RowsOut(std::uint32_t visit, bool value, cache::Rows first,
               cache::Rows end, std::byte* dst) const;
  void RowsIn(std::uint32_t visit, bool value, cache::Rows first,
              cache::Rows end, const std::byte* src);
  void ConvVisitOut(std::uint32_t visit, std::size_t inner, std::size_t n,
                    std::byte* dst) const;
  void ConvVisitIn(std::uint32_t visit, std::size_t inner, std::size_t n,
                   const std::byte* src);
  void SetHooks(SessionHooks*);
  void SetKvarnTail(const ::gufo::hip::KvarnTail& tail);
  void KvarnRecordsOut(std::uint32_t visit, cache::Rows first, cache::Rows end,
                       std::byte* dst) const;
  void KvarnRecordsIn(std::uint32_t visit, cache::Rows first, cache::Rows end,
                      const std::byte* src);
  [[nodiscard]] cache::Adapter::RetainedRows KvarnRetainRecords(
      std::uint32_t visit, cache::Rows first, cache::Rows end);
  void KvarnPlaneOut(std::uint32_t visit, std::size_t offset, std::size_t n,
                     std::byte* dst) const;
  void KvarnPlaneIn(std::uint32_t visit, const std::byte* src);
  void DraftOut(StateMeta& meta) const;
  void DraftFOut(std::size_t inner, std::size_t n, std::byte* dst) const;
  void DraftFIn(std::size_t inner, std::size_t n, const std::byte* src);
  void DraftIn(const StateMeta& meta);
  [[nodiscard]] std::span<const std::byte> RowsView(std::uint32_t visit,
                                                    bool value,
                                                    cache::Rows first,
                                                    cache::Rows end) const;
  [[nodiscard]] cache::Adapter::RetainedRows RetainRows(std::uint32_t visit,
                                                        bool value,
                                                        cache::Rows first,
                                                        cache::Rows end);
  static void DeviceBytesOut(const void* src, std::size_t n, std::byte* dst);
  void SetFrontier(std::size_t position, std::vector<float> logits);

private:
  void PrepareAppend(std::size_t count, bool prefill = false);
  [[nodiscard]] mem::Region* GlobalRegion(std::uint32_t visit,
                                          bool value) const;
  [[nodiscard]] bool DemandMapped() const;
  void GlobalRowsOut(std::uint32_t visit, bool value, cache::Rows first,
                     cache::Rows end, std::byte* dst) const;
  void GlobalRowsIn(std::uint32_t visit, bool value, cache::Rows first,
                    cache::Rows end, const std::byte* src);
  struct Stream {
    void* base;
    std::size_t rows;
    bool global;
  };
  Stream RowStream(std::uint32_t visit, bool value) const;
  friend class Engine;
  Session(std::size_t visits, std::size_t draft_layers);
  SessionHooks* hooks_ = nullptr;
  friend struct core::plan::PassFrame;
  friend struct core::plan::LaneRequest<Session>;
  std::uint64_t MutationEpoch() const { return mutation_epoch_; }
  const void* SubmissionOwner() const;
  std::uint32_t max_context() const { return context_; }
  void RestoreFrontier(std::uint32_t position) {
    RestorePosition(position);
    failed_ = false;
  }
  std::uint32_t context_{};
  bool failed_{};
  Drafter::State draft_;  // DSpark context (Engine::AttachDrafter)
  std::size_t bytes_ = 0;
  mutable std::vector<float> logits_;
  // The logits of the last token on the device (Engine::Step and
  // CommitVerify without host rows); logits_ is refreshed from them when
  // logits_stale_.
  float* dlogits_ = nullptr;
  mutable bool logits_stale_ = false;
  std::size_t vocab_ = 0;
  struct Slot {
    void* k = nullptr;  // f16 [rows][1024]
    void* v = nullptr;
    float* conv = nullptr;  // [6656][3]
    bool global = false;
    std::size_t rows = 0;  // global: max_context; SWA: ring size
    /// KVarN global visit: k and v are the FP16 planes (kKvarnPlaneRows
    /// rows, KvarnFp16Row), `rec` the record region (kvarn_layout.hpp).
    void* rec = nullptr;
  };
  std::vector<Slot> slots_;
  void* tbl_ = nullptr;  // device table of the 48 slots (fast::SlotEntry[48])
  /// The declared state (Engine::DeclareState), allocated by the core.
  std::unique_ptr<mem::SessionState> state_;
  /// Regions of the global-attention K and V rows, backed as rows are written.
  std::vector<std::shared_ptr<mem::Region>> regions_;
  /// The same regions by stream: [visit * 2 + value], visits 48..50 the
  /// drafter's layers; null for a window ring. A KVarN visit's record region
  /// is at [visit * 2] ([visit * 2 + 1] null).
  std::vector<std::shared_ptr<mem::Region>> stream_regions_;
  KvType kv_ = KvType::kFp16;
  KvarnFormat kvarn_{};
  hip::KvarnTail kvarn_tail_ = KvarnResetTail();
  /// The record regions (also in regions_), backed in sub-rows.
  std::vector<std::shared_ptr<mem::Region>> kvarn_regions_;
  /// Installed programs are shared. A session selects the materialized base
  /// outputs at configuration time and supplies its own [matrix][stack] words.
  struct TermLayout {
    bool kv{}, output{}, experts{};
  };
  std::vector<TermLayout> term_layout_;
  bool head_term_{};
  std::shared_ptr<const adapt::SessionLoras> lora_;
  std::shared_ptr<void> lora_words_;
};

class Engine {
public:
  /// Binds and uploads the weights of `reader` (must stay alive as long as the
  /// Engine).
  /// `kv`: the storage of the global visits' K/V (--kv-cache-type).
  /// `dense`: --inkling-dense-precision (dense_precision.hpp); kQ8_0
  /// quantizes the file's BF16 dense matrices and the LM head at load.
  [[nodiscard]] static std::unique_ptr<Engine> Create(
      std::shared_ptr<const core::GgufReader> reader, std::uint32_t max_context,
      std::string* error, KvType kv = KvType::kFp16,
      DensePrecision dense = DensePrecision::kAsStored,
      std::optional<std::size_t> sessions = std::nullopt);
  ~Engine();

  [[nodiscard]] const Inkling2Config& config() const { return weights_.config; }
  [[nodiscard]] std::size_t weight_bytes() const {
    return capacities_.weights.bytes;
  }
  /// Dense matrices quantized from BF16 to Q8_0 at load (0 unless
  /// DensePrecision::kQ8_0 found BF16 ones). They change the model's
  /// numerics, so the cache identity names them.
  [[nodiscard]] std::size_t dense_q8_tensors() const {
    return dense_q8_tensors_;
  }
  [[nodiscard]] std::size_t session_bytes() const;
  /// The part of session_bytes() in demand-mapped regions (0 without them).
  [[nodiscard]] std::size_t demand_mapped_bytes() const;
  /// Session state pages (src/ext/session_state.hpp), shared by every
  /// session: demand-mapped where the device has virtual memory management,
  /// whole allocations otherwise.
  [[nodiscard]] const std::shared_ptr<mem::StatePages>& state_pages() const {
    return pages_;
  }
  [[nodiscard]] bool demand_mapped() const;
  /// Growing (kContext) regions of one session, and the pages of one session
  /// at its full context.
  [[nodiscard]] std::size_t context_regions() const;
  [[nodiscard]] std::size_t context_pages() const;
  /// One row block of admission: block_rows() positions of every growing
  /// stream take at most pages_per_block() pages (1,024 rows and one page
  /// per region for fp16; KVarN: the positions one record page holds).
  [[nodiscard]] std::size_t block_rows() const;
  [[nodiscard]] std::size_t pages_per_block() const;
  [[nodiscard]] KvType kv_type() const { return kv_; }
  [[nodiscard]] const KvarnFormat& kvarn_format() const { return kvarn_; }
  /// Tokens of one prefill pass. A pass costs about 115 ms however few tokens
  /// it carries (every routed expert is dequantised once per visit), so wider
  /// passes are faster per token; the activations and every session's window
  /// rings grow with it. Prefill is bit-identical for any split.
  static constexpr std::uint32_t kUbatch = 4096;
  [[nodiscard]] std::uint32_t ubatch() const { return ubatch_; }
  [[nodiscard]] std::uint32_t max_context() const {
    return capacities_.context;
  }
  /// Rows of one sliding-window ring (window + ubatch); the cache layer
  /// sizes against it.
  [[nodiscard]] std::uint32_t ring_rows() const { return 1024 + ubatch_; }

  [[nodiscard]] std::unique_ptr<Session> NewSession();
  void Reset(Session& s);

  /// Receives the logits of `count` consecutive positions starting at `first`
  /// (index into the `tokens` span of the Forward call), `count x vocab_text`
  /// floats, soft-capped.
  using LogitsSink = std::function<void(std::size_t first, std::size_t count,
                                        const float* data)>;

  /// Captured private state at an in-pass checkpoint boundary `position` inside
  /// a Forward ubatch ending at `valid_end`. When `conv`/`draft_f` are null or
  /// `logits` is empty, the live session itself stands at `position`.
  struct PrefillCheckpoint {
    std::size_t position = 0;
    std::size_t valid_end = 0;
    const float* conv = nullptr;     // device [48][6656][3]
    std::span<const float> logits;   // host [vocab_text]
    const float* draft_f = nullptr;  // device [2304]
    std::size_t draft_first = 0;
    std::size_t draft_valid = 0;
    std::size_t draft_f_pos = static_cast<std::size_t>(-1);
  };
  using PrefillCheckpointConsumer =
      std::function<void(std::size_t index, const PrefillCheckpoint&)>;
  /// Whether `boundary` can be captured in-pass inside a Forward of `consumed`
  /// tokens starting at `offset` (all window rows for `boundary` remain intact
  /// at the end of its ubatch).
  [[nodiscard]] bool CanCaptureInPass(std::size_t offset, std::size_t consumed,
                                      std::size_t boundary) const;
  /// Temporary device bytes needed to capture one interior boundary in-pass.
  [[nodiscard]] std::size_t PrefillCheckpointScratchBytes() const;

  /// Evaluates prompt `tokens` at the session position (ubatched). Afterwards
  /// `s.logits()` holds the last token's logits. With `sink`, the logits of
  /// every token are also delivered. Throws std::runtime_error on failure or
  /// when the context is exhausted. With `yield`, groups >= 2 and a
  /// callback, the call yields between visit groups. With `rows`, the
  /// listed token positions take the given input rows instead of an embedding.
  /// Every call, however short, takes the prompt arithmetic, and a token's
  /// rows do not depend on how the prompt is split into calls: a restored
  /// prefix plus a tail equals one call over the whole prompt, bit for bit.
  void Forward(Session& s, std::span<const std::int32_t> tokens,
               const LogitsSink& sink = {}, const PrefillYield* yield = nullptr,
               std::span<const InputRows> rows = {},
               std::span<const std::size_t> checkpoints = {},
               const PrefillCheckpointConsumer& on_checkpoint = {});
  /// One decode step of `token` (the decode arithmetic, as Step); afterwards
  /// `s.logits()` holds its logits on the host.
  void Decode(Session& s, std::int32_t token);

  /// Waits for all queued device work (M2: the cache adapter copies state with
  /// hipMemcpy).
  void Synchronize();
  /// Allocates the area a prefill pass spills its live activations to while
  /// another session runs in its yield (13 x ubatch x 2304 F32). A host with
  /// several sessions calls it at load; otherwise the first such yield does.
  void ReserveYieldSpill();

  [[nodiscard]] const core::Capacities& capacities() const {
    return capacities_;
  }
  /// Rows of one session's verification step: the anchor and its drafts
  /// (up to 63 copied ones).
  static constexpr std::size_t kMaxVerifyRows = 64;
  /// Rows of a verification step of several sessions, in all.
  static constexpr std::size_t kMaxBatchVerifyRows = 16;
  /// One decode step (one token each) for distinct sessions within the loaded
  /// capacity under a single lock. The runner's `AdvanceBatch` calls it. M3:
  /// one graph launch reads the weights once for all tokens (GEMV -> small GEMM
  /// over the tokens, MoE per (token, expert) pair, attention per session);
  /// each session's `logits()` holds its result. `BeforeWrite` fires for every
  /// session. Falls back to running the sessions one after another when a layer
  /// has no fast kernels or INKLING2_NOBATCH is set. True when DecodeBatch can
  /// run several sessions as one step (otherwise it runs them one by one).
  [[nodiscard]] bool batch_capable() const;
  void DecodeBatch(std::span<Session* const> sessions,
                   std::span<const std::int32_t> tokens);
  /// Per-row parameters for GPU-side linear sampling (temperature <= 0 skips
  /// the row).
  struct LinearSample {
    float temperature = 0.f;
    float min_p = 0.f;
    double u = 0.0;
  };
  /// DecodeBatch (batch_capable() only) whose logits stay on the device
  /// (`logits()` reads them when asked): `argmax` (when non-null) receives
  /// each row's argmax, `sampled` (with `linear`) receives GPU linear samples
  /// for rows with temperature > 0, and the rows with host[i] set are also
  /// copied to `rows` ([sessions][vocab_text], valid until the next step).
  void DecodeBatchRows(std::span<Session* const> sessions,
                       std::span<const std::int32_t> tokens,
                       std::span<const bool> host, std::span<const float>* rows,
                       std::int32_t* argmax,
                       std::span<const LinearSample> linear = {},
                       std::int32_t* sampled = nullptr);

  // A live verification owns the engine's packed rows until resolved or
  // dropped. Unselected lanes keep their published frontier. The engine
  // and participating sessions must outlive the lease.
  class Verification {
  public:
    Verification(Verification&& other) noexcept;
    ~Verification();
    Verification(const Verification&) = delete;
    Verification& operator=(const Verification&) = delete;

  private:
    friend class Engine;
    explicit Verification(Engine& engine) : engine_(&engine) {}
    Engine* engine_;
  };
  [[nodiscard]] std::size_t VerifyRows(const Session& s) const;
  [[nodiscard]] Verification Verify(Session& s,
                                    std::span<const std::int32_t> tokens,
                                    std::span<const float>* logits,
                                    std::int32_t* argmax = nullptr,
                                    std::span<const LinearSample> linear = {},
                                    std::int32_t* sampled = nullptr);
  [[nodiscard]] Verification VerifyBatch(
      std::span<Session* const> sessions, std::span<const std::size_t> counts,
      std::span<const std::int32_t> tokens, std::span<const float>* logits,
      std::int32_t* argmax, std::span<const LinearSample> linear = {},
      std::int32_t* sampled = nullptr);
  void ReadVerifyRows(std::size_t first, std::size_t count,
                      std::span<const float>* out);
  void CommitVerify(Verification& pass, Session& s, std::size_t keep,
                    std::span<const float> logits);
  void Retain(Verification& pass, std::span<Session* const> sessions,
              std::span<const std::size_t> keeps,
              std::span<const std::span<const float>> logits = {});

  /// DSpark drafting. AttachDrafter loads the draft GGUF; call it before the
  /// first NewSession (sessions then also hold the draft context, which every
  /// Forward, DecodeBatch and CommitVerify extends). DraftReady: whether
  /// Propose can run at the session position; Propose writes up to `n`
  /// greedy proposals that follow `anchor` (the token at the session
  /// position).
  [[nodiscard]] bool AttachDrafter(
      const std::string& path, std::string* error,
      DraftPrecision precision = DraftPrecision::kQ8_0,
      std::uint32_t requested = dsp::kBlock - 1);
  [[nodiscard]] bool has_drafter() const;
  [[nodiscard]] bool DraftReady(const Session& s) const;
  int Propose(Session& s, std::int32_t anchor, int n, std::int32_t* out,
              float* confidence = nullptr, const Drafter::More& more = {},
              const Drafter::Coupled* coupled = nullptr);

  /// One decode step of `token` that leaves the logits on the device (the
  /// session copies them when read) and writes their argmax (the greedy
  /// sampler's choice): Forward of one token without the copy.
  /// Proposals of several distinct sessions in one drafter pass (up to
  /// dsp::kHeadSessions); each one's drafts are those Propose gives it.
  struct ProposeRequest {
    Session* session = nullptr;
    std::int32_t anchor = 0;
    int n = 0;
    std::int32_t* out = nullptr;
    float* confidence = nullptr;
    Drafter::More more;
    const Drafter::Coupled* coupled = nullptr;
    int done = 0;  // out
  };
  void ProposeBatch(std::span<ProposeRequest> requests);
  void Step(Session& s, std::int32_t token, std::int32_t* argmax);

  /// Per-session multi-LoRA. AttachLoras
  /// loads the `--lora` adapters onto the model's AdaptationSchema
  /// (adaptation.hpp) and uploads each once; false with *error. Without it
  /// (or with no specs) every pass keeps its routes and kernels.
  [[nodiscard]] bool AttachLoras(std::span<const adapt::LoraSpec> specs,
                                 std::string* error);
  /// The loaded adapters; null without any.
  [[nodiscard]] std::shared_ptr<const adapt::LoraRegistry> loras() const;
  /// Selects `loras` (null or empty: none) for every later pass of `s`
  /// (prefill, decode, verification and the DSpark proposal head). A
  /// session's state depends on its selection; the caller's cache identity
  /// carries it (the runner salts it). Adapted layers take unfused routes
  /// for the adapted sessions' rows only, and steps with an adapted session
  /// run without a decode graph; an unadapted row of a mixed batch keeps
  /// its bits. Throws std::invalid_argument without loaded adapters or for
  /// a selection of another registry.
  void ConfigureLora(Session& s,
                     std::shared_ptr<const adapt::SessionLoras> loras);

  /// Optional per-visit hidden-state tap for bisecting against llama.cpp:
  /// called with the visit index (0..47), a label ("l_out" or "ffn_inp") and
  /// the first token's [2304] row.
  using Tap = std::function<void(int visit, const char* what,
                                 const std::vector<float>& row)>;
  void SetTap(Tap tap) { tap_ = std::move(tap); }

private:
  Engine() = default;
  bool Owns(const Session* session) const;
  void PrepareDecode(std::span<Session* const> sessions,
                     std::span<const std::int32_t> tokens);
  void CheckTokens(std::span<const std::int32_t> tokens) const;
  /// The buffers of one session: per visit K and V (global visits grow with
  /// the context, window visits are rings) and the convolution history.
  struct StateLayout {
    mem::StateDeclaration state{Session::kKvMarginRows};
    struct Slot {
      mem::StateBufferId k{}, v{}, conv{}, records{};
      bool global{}, compressed{};
      std::size_t rows{};
    };
    std::vector<Slot> slots;
    mem::StateBufferId table{};
    std::array<mem::StateBufferId, 3> dk{}, dv{};  // with a drafter
    mem::StateBufferId df{};
    mem::StateBufferId logits{};
  };
  /// Measures whether the decode weight prefetch pays on this device and
  /// keeps it only then.
  void CalibrateDecodePrefetch();
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Inkling2Weights weights_;
  std::shared_ptr<const core::GgufReader> reader_;
  std::size_t dense_q8_tensors_ = 0;
  core::Capacities capacities_{};
  bool configured_batch_{};
  std::uint32_t ubatch_ = kUbatch;
  KvType kv_ = KvType::kFp16;
  KvarnFormat kvarn_{};
  std::shared_ptr<mem::StatePages> pages_;
  Tap tap_;
  std::mutex mutex_;
};

}  // namespace gufo::models::inkling2
