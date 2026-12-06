#ifndef GUFO_MODELS_QWEN4EXP_RUNTIME_EXECUTOR_HPP_
#define GUFO_MODELS_QWEN4EXP_RUNTIME_EXECUTOR_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/core/adapt/lora_registry.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/kv_block_pool.hpp"
#include "src/core/hip/kvarn_layout.hpp"
#include "src/core/hip/scratch_arena.hpp"
#include "src/core/session_mode.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen/vision/device_input.hpp"
#include "src/models/qwen4exp/abliteration.hpp"
#include "src/models/qwen4exp/continuation_hooks.hpp"
#include "src/models/qwen4exp/dynamic_abliteration.hpp"
#include "src/models/qwen4exp/kernels/rocm/exl3_moe.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/kernels/rocm/lora.hpp"
#include "src/models/qwen4exp/mtp_sampling.hpp"
#include "src/models/qwen4exp/ngram.hpp"
#include "src/models/qwen4exp/route_policy.hpp"
#include "src/models/qwen4exp/runtime/blaslt.hpp"
#include "src/models/qwen4exp/runtime/device_model.hpp"

namespace gufo::models::qwen4exp::rocm {

class Executor;
class SnapshotAllocator;
struct ArgmaxCandidate;
struct SnapshotHeader;
struct SnapshotRegistry;
struct SnapshotLineage;
struct PrefillCheckpoint;

struct SnapshotBlock;
struct SnapshotChunk;

/// Fills `batch` with one entry per linear layer in `linear` that holds a
/// state, in layer order: `entry(slot, il, layer)` sets that entry's
/// fields. False when the layers exceed GdnRestoreLayers::kMax (the caller
/// then takes its per-layer route).
template<class Layers, class Entry>
bool GatherGdnLayers(Layers& linear, GdnRestoreLayers& batch, Entry entry) {
  for (std::size_t il = 0; il < linear.size(); ++il) {
    auto& l = linear[il];
    if (l.state == nullptr)
      continue;
    if (batch.count == GdnRestoreLayers::kMax)
      return false;
    entry(batch.count++, il, l);
  }
  return true;
}

/// Sessions one batched pass packs (ForwardBatch, MtpForwardBatch, a
/// decode cohort; ModelOptions::decode_concurrency's limit).
inline constexpr std::uint32_t kBatchSessions = 8;
/// Rows per session a batched decode verifies at once, and the row count of
/// one decode segment of a wide pass.
inline constexpr std::uint32_t kDecodeRows = 8;
/// Additive abliteration profiles (R5) a model can hold: the bits of a
/// site's additive mask.
inline constexpr std::uint32_t kMaxAdditiveProfiles = 8;

/// The indexer's pooled blocks for a pass whose rows end at `end`, with
/// `blocks` pooled before it. Sparse selection starts once a query sees more
/// than indexer_top_k rows; from then on every complete block is pooled.
struct PooledBlocks {
  bool sparse{false};         ///< the pass selects blocks
  std::uint32_t complete{0};  ///< blocks complete at `end`
  std::uint32_t pool{0};      ///< blocks the pass pools
  std::uint32_t after{0};     ///< blocks pooled after the pass
};
[[nodiscard]] inline PooledBlocks PooledBlocksAt(
    const Config& c, std::uint32_t end, std::uint32_t blocks) noexcept {
  // Config guarantees a nonzero compress_ratio.
  const bool sparse = end > c.indexer_top_k;
  const std::uint32_t complete = end / c.compress_ratio;
  return {sparse, complete, sparse && complete > blocks ? complete - blocks : 0,
          sparse ? complete : blocks};
}

/// Mutable checkpoint state is copied immediately; committed rows borrow
/// append-only device storage until a rewind needs their shared device copy.
/// Byte readers assemble the payload under the same lock used by writers.
class SnapshotState {
public:
  void Materialize() const;
  [[nodiscard]] std::uint64_t DeviceBytes() const;

private:
  friend class Executor;
  friend class Session;
  friend struct SnapshotRegistry;
  struct Saved {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::shared_ptr<const SnapshotChunk> chunk;
  };
  struct Region {
    void* device;
    std::uint8_t* host;
    std::uint64_t bytes;
    std::uint64_t live_bytes;
    std::uint64_t pending_bytes;
    std::uint64_t row_bytes;
    bool draft;
    bool pooled;
    std::vector<Saved> saved;
  };
  void Preserve(std::uint32_t position, std::uint32_t mtp_position,
                std::uint32_t blocks, std::uint32_t mtp_blocks,
                bool detach = true) const;
  /// Materialize with the registry mutex already held.
  void MaterializeLocked() const;
  std::shared_ptr<SnapshotRegistry> registry_;
  std::shared_ptr<const SnapshotLineage> lineage_;
  std::shared_ptr<void> storage_;
  mutable std::vector<Region> regions_;
  std::uint8_t* payload_ = nullptr;
  mutable std::shared_ptr<void> mutable_storage_;
  std::uint8_t* mutable_device_ = nullptr;
  std::uint64_t mutable_offset_ = 0;
  std::uint64_t mutable_bytes_ = 0;
  // The other small non-row regions (indexer ring, draft state, kept rows),
  // also frozen on the device until a byte reader needs them. Copying them
  // into untouched pageable payload pages cost several ms per capture.
  struct Extra {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::uint8_t* device;
  };
  mutable std::vector<Extra> extras_;
  mutable std::shared_ptr<void> extra_storage_;
  std::uint64_t extra_bytes_ = 0;
};

/// The KVarN plan of one forward over rows [start, start + rows): decode and
/// verification passes of at most 128 rows quantize a group that ends inside
/// the pass in each layer (hip::PlanKvarnPass); prompt chunks of any width
/// write a staging buffer and quantize their completed groups before
/// attention (hip::PlanKvarnPrefill).
struct KvarnPass {
  bool prefill{false};
  std::uint32_t start{0};
  std::uint32_t rows{0};
  /// Prefill: staging row 0's position (the chunk's cell start), and the
  /// first group start the chunk quantizes (its group floor).
  std::uint32_t staging_first{0};
  std::uint32_t quant_first{hip::kKvarnSinkTokens};
  std::uint32_t flushed_end{hip::kKvarnSinkTokens};
};

/// Per-sequence state on the device: recurrent SSM state, KV and indexer
/// caches, PLE conv history, plus the host-side n-gram window. A
/// speculative forward additionally keeps per-token snapshots of every
/// recurrent buffer so the batch can be cut back to its accepted prefix.
class Session {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] bool mtp_enabled() const noexcept { return mtp_enabled_; }
  /// Whether this session's passes capture the DFlash-2 taps
  /// (Executor::Options::dflash_layers): every speculative session of a
  /// model with a drafter, fixed at creation (its graphs record the taps).
  [[nodiscard]] bool dflash_taps() const noexcept { return dflash_taps_; }
  /// Trunk attention K/V are KVarN records of width `kvarn_bits()`.
  [[nodiscard]] bool kvarn() const noexcept { return kvarn_; }
  [[nodiscard]] int kvarn_bits() const noexcept { return kvarn_bits_; }
  /// Storage of every linear layer's recurrent state
  /// (Executor::Options::recurrent_state).
  [[nodiscard]] GdnStateFormat state_format() const noexcept {
    return state_format_;
  }
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  /// Drops every token; the next Forward starts at position 0. Cache slot
  /// reassignment may retain bounded MTP scratch and its recorded graphs.
  void Reset(bool reuse_mtp = false);
  /// Null turns the projection OFF. Turning it ON or OFF drops recorded
  /// graphs; other settings are written in place to this session's device
  /// copy, which captured graphs read at run time, so graphs are kept.
  /// `table` is the profile set the settings resolve against (the request's
  /// snapshot, Executor::Abliteration); the session holds it while ON, so
  /// the direction rows its device settings name stay allocated.
  void ConfigureAbliteration(
      std::shared_ptr<const qwen::AbliterationSettings> settings,
      std::shared_ptr<const AbliterationTable> table);
  [[nodiscard]] bool AbliterationEnabled() const {
    return abliteration_ != nullptr;
  }
  /// Stacked LoRA adapters (Executor::UploadLoras) for the passes that
  /// follow; null or empty turns them OFF. Indices and scales are written in
  /// place to this session's device words, which captured graphs read at run
  /// time; a change of the set of adapted matrices drops recorded graphs.
  /// Throws std::invalid_argument for an adapter the executor did not upload.
  void ConfigureLora(std::shared_ptr<const adapt::SessionLoras> loras);
  /// The session's stacked adapters while ON, else null.
  [[nodiscard]] const adapt::SessionLoras* Lora() const noexcept {
    return lora_.get();
  }
  /// The session's effective settings while ON, else null.
  [[nodiscard]] const qwen::AbliterationSettings* Abliteration() const {
    return abliteration_.get();
  }
  /// The settings that computed this session's first `tokens` tokens: null
  /// for OFF, also before a dynamic profile's switch point
  /// (qwen::AbliterationForState).
  [[nodiscard]] const qwen::AbliterationSettings* AbliterationFor(
      std::size_t tokens) const noexcept {
    return qwen::AbliterationForState(abliteration_.get(), tokens);
  }
  /// Dynamic abliteration (R2): while set and OFF, this session's trunk
  /// passes score the loaded detectors (Executor::Detects) and keep the last
  /// pass's rows (DetectorScores). Either call drops the kept rows.
  void SetDetection(bool on) {
    detect_ = on;
    detect_rows_ = 0;
  }
  /// The last scored pass; `id` 0 before any.
  [[nodiscard]] DetectorPass DetectorScores() const {
    return {detect_rows_ ? detect_pass_ : 0, detect_first_, detect_rows_,
            detect_prefill_,
            std::span<const float>(detect_scores_)
                .first(std::size_t{detect_rows_} * kDetectorColumns)};
  }
  /// Standalone collection only: called after each layer with the pass's
  /// post-layer residual rows ([rows][hc_dim]): the last row, or with
  /// `all_rows` every row of the pass (answer-token collection, R5).
  using ActivationObserver =
      std::function<void(std::uint32_t, std::span<const float>)>;
  void SetActivationObserver(ActivationObserver observer,
                             bool all_rows = false) {
    activation_observer_ = std::move(observer);
    observe_all_rows_ = all_rows;
  }
  // Stable device table; only newly mapped entries are uploaded before writes.
  void EnsureKvRows(std::uint32_t rows);
  void TrimKvRows(std::uint32_t rows);
  void PrepareKvRestoreRows(std::uint32_t rows);
  void EnsureKvRestoreBlock(std::uint32_t logical);
  void MapKvBlock(std::uint32_t logical, std::uint32_t physical);
  void UploadKvTable();
  void UnshareKvRows(std::uint32_t first, std::uint32_t end);
  void ReleaseMappedKvBlocks(std::size_t first = 0) noexcept;
  static constexpr std::uint32_t kUnmappedKvBlock = ~std::uint32_t{0};
  std::uint32_t ReserveKvRows(std::uint32_t rows, std::uint32_t margin);
  std::uint32_t ReleaseKvReservation() noexcept;
  [[nodiscard]] std::size_t MappedKvBlocks() const { return kv_blocks_.size(); }

  void SetCancellationCheck(std::function<bool()> check);
  [[nodiscard]] bool CheckCancellation(std::string* error) const;
  [[nodiscard]] bool Cancelled() const noexcept { return cancelled_; }
  /// Whether the last ForwardWide failed or was cancelled and put the
  /// session back exactly where it was before that pass (recurrent states,
  /// histories, n-gram history, no pending batch): it may decode again.
  [[nodiscard]] bool WidePassUndone() const noexcept {
    return wide_pass_undone_;
  }
  [[nodiscard]] std::uint64_t MutationEpoch() const noexcept {
    return mutation_epoch_;
  }
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;
  [[nodiscard]] std::size_t RollbackBytes() const noexcept {
    return rollback_bytes_;
  }
  [[nodiscard]] std::size_t VisionBytes() const noexcept {
    return vision_input_.Bytes();
  }
  [[nodiscard]] std::size_t GraphCount() const noexcept {
    return graphs_.size();
  }
  /// PLE rows this session has gathered, including prefetches, since creation.
  [[nodiscard]] NgramTotals NgramRowTotals() const noexcept {
    return ngram_counters_.Load();
  }
  [[nodiscard]] bool OwnsSnapshot(
      const SnapshotState& snapshot) const noexcept {
    return snapshots_ == snapshot.registry_;
  }
  void ConfigureVision(std::shared_ptr<const qwen::vision::Prompt> prompt,
                       std::shared_ptr<qwen::vision::Encoder> encoder,
                       hipStream_t stream);
  void PrepareVision(hipStream_t stream);
  void RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                           hipStream_t stream);
  [[nodiscard]] const qwen::vision::RopeLayout& VisionLayout() const noexcept {
    return vision_input_.layout();
  }

private:
  friend class Executor;
  friend struct ExecutorTestAccess;
  friend struct PrefillCheckpoint;
  friend class gufo::models::qwen4exp::ContinuationAdapter;
  Session() = default;

  struct LinearState {
    float* conv_state{nullptr};    ///< [kernel-1][channels]
    void* state{nullptr};          ///< [v_heads][d][d], GdnStateFormat
    RollbackRows conv_snapshots;   ///< [max_spec-1][kernel-1][channels]
    RollbackRows state_snapshots;  ///< GdnRollbackRowFloats records
    /// [kGdnChainSlots][GdnRollbackRecordFloats]: the update rows of the
    /// chained state (GdnChainWords), allocated with the session.
    float* ring{nullptr};
  };
  struct AttentionState {
    const qwen::vision::DeviceRope* rope{nullptr};
    /// K and V rows of kv_heads * d halves: block planes addressed through
    /// kv_blocks (KvBlockGeometry), or contiguous [max_context] rows.
    __half* k_cache{nullptr};
    __half* v_cache{nullptr};
    float* index_k{nullptr};  ///< [index_capacity][indexer_dim] raw ring
    /// Rows of the index_k ring (Session::index_capacity_), its modulus.
    std::uint32_t index_capacity{0};
    __half* block_k{nullptr};  ///< [max_context/ratio][indexer_dim]
    /// Block table of k_cache, v_cache and block_k (kernels.hpp
    /// kKvPooledRatio); null for contiguous rows.
    const std::uint32_t* kv_blocks{nullptr};
    /// KVarN layers (Options::kvarn): this layer's FP16 sink and tail ring
    /// and record plane, and the session's pass plan. Null for FP16 K/V,
    /// where k_cache/v_cache hold the rows.
    __half* kvarn_k{nullptr};
    __half* kvarn_v{nullptr};
    std::uint8_t* kvarn_records{nullptr};
    const KvarnPass* kvarn_pass{nullptr};
  };
  /// Per-launch values the kernels read from device memory, so a captured
  /// graph replays at any position.
  struct Control {
    std::uint32_t position;      ///< first position of the trunk batch
    std::uint32_t blocks;        ///< indexer blocks pooled so far
    std::uint32_t mtp_position;  ///< first position of the draft batch
    std::int32_t hidden_row;     ///< kept trunk row the draft reads, or -1
    std::uint32_t mtp_blocks;    ///< complete predictor indexer blocks
    /// The chain words of a chained Forward; read only by the pass that
    /// uploaded them (other passes upload their own control).
    GdnChainWords gdn_chain;
  };
  struct MtpState {
    __half* k_cache{nullptr};
    __half* v_cache{nullptr};
    float* index_k{nullptr};
    __half* block_k{nullptr};
    const std::uint32_t* kv_blocks{nullptr};  ///< the session's block table
    std::uint32_t blocks{0};
    float* h{nullptr};  ///< [hc_dim] wide residual handed to the next draft
    float* target_hidden{nullptr};  ///< last max_speculative trunk rows
    std::uint32_t position{0};
    bool residual_valid{false};
    /// The request's draft table (draft_vocab.hpp): kMtpDraftExtraRows
    /// output() rows and their token IDs, -1 for an empty slot.
    std::uint8_t* draft_rows{nullptr};
    std::int32_t* draft_ids{nullptr};
  };

  mutable bool cancelled_{false};
  std::uint64_t mutation_epoch_{0};
  bool wide_pass_undone_{false};  ///< WidePassUndone()
  const Executor* owner_{nullptr};
  qwen::vision::DeviceInput vision_input_;
  std::uint32_t max_context_{0};
  bool mtp_enabled_{false};
  bool dflash_taps_{false};
  std::shared_ptr<const qwen::AbliterationSettings> abliteration_;
  /// The profile table abliteration_ resolved against, held while ON.
  std::shared_ptr<const AbliterationTable> abliteration_table_;
  /// Executor::detector_generation_ when this session's graphs were
  /// recorded; a different value drops them (Executor::Run).
  std::uint64_t detector_generation_{0};
  /// qwen::AbliterationDeviceWords floats, allocated when first turned ON
  /// and kept (graph arguments point at it). Shared with checkpoint views.
  std::shared_ptr<float> abliteration_device_;
  /// Several profiles ON (Executor::CombineAbliterationBlocks): the device
  /// block projecting at each site (AbliterationWeightIndex - 1), -1 where
  /// no profile has a strength. Empty for one profile, whose single block
  /// runs at every site.
  std::vector<std::int16_t> abliteration_sites_;
  /// Union rows this session's combination holds (Executor::AcquireUnion),
  /// released when the settings change or the session ends. Never copied to
  /// checkpoint views.
  std::vector<std::string> abliteration_unions_;
  /// A combination's additive profiles (R5): their blocks start at
  /// abliteration_add_first_ (one per profile, load order), and each site's
  /// mask names those with a nonzero strength there; they add after the
  /// site's suppression block.
  std::vector<std::uint8_t> abliteration_add_sites_;
  std::uint32_t abliteration_add_first_{0};
  /// ConfigureLora: the stacked adapters while ON, their device words
  /// ([adapted matrices][kMaxSessionLoras] LoraWord, allocated when first
  /// turned ON and kept: graph arguments point at it; shared with checkpoint
  /// views) and which adapted matrices any of them adapts.
  std::shared_ptr<const adapt::SessionLoras> lora_;
  std::shared_ptr<LoraWord> lora_words_;
  std::vector<bool> lora_matrices_;
  /// SetDetection and the last scored pass (DetectorPass).
  bool detect_{false};
  std::vector<float> detect_scores_;
  std::uint32_t detect_first_{0};
  std::uint32_t detect_rows_{0};
  bool detect_prefill_{false};
  std::uint64_t detect_pass_{0};
  ActivationObserver activation_observer_;
  bool observe_all_rows_{false};
  std::uint32_t index_capacity_{0};  ///< power-of-two raw indexer ring rows
  std::uint32_t position_{0};
  ContinuationHooks* continuation_hooks_{nullptr};
  std::vector<LinearState> linear_;
  std::vector<AttentionState> attention_;
  float* ple_history_{nullptr};  ///< [PleConvHistory()][hc_dim]
  /// KVarN trunk K/V (plan/exl3/archive/F1-KVARN-DESIGN.md): which rows are
  /// quantized, the current forward's plan and the FP16 sink/tail rows
  /// ([K|V][attention layer][kKvarnFp16Tokens][kv row]).
  bool kvarn_{false};
  int kvarn_bits_{4};
  GdnStateFormat state_format_{GdnStateFormat::kFp32};
  hip::KvarnTail kvarn_tail_{};
  KvarnPass kvarn_pass_{};
  __half* kvarn_fp16_{nullptr};
  std::uint8_t* kvarn_records_{nullptr};  ///< record plane, attention layer 0
  std::size_t kvarn_records_pitch_{0};    ///< bytes per layer of that plane
  std::uint32_t* kv_table_{nullptr};
  std::shared_ptr<hip::KvBlockPool> kv_pool_;
  hip::KvBlockReservation kv_reservation_;
  hip::HostAllocations kv_table_host_owner_;
  std::uint32_t* kv_table_host_{nullptr};
  std::vector<std::uint32_t> kv_blocks_;
  std::size_t kv_unmapped_blocks_{0};

  RollbackRows ple_snapshots_;  ///< [max_spec-1][PleConvHistory()][hc_dim]
  NgramHistory ngram_;
  std::vector<NgramHistory> ngram_snapshots_;
  // Prefetches count against the const session that will consume them.
  mutable NgramCounters ngram_counters_;
  std::uint32_t spec_base_{0};    ///< position before the speculative batch
  std::uint32_t spec_tokens_{0};  ///< tokens of the pending speculative batch
  /// The chained recurrent state (GdnChainWords; plan/serving/FN-F-NOTES.md
  /// item 6): the update rows from ring slot chain_start_ that the states in
  /// memory still lack, the FP16 rounding mask by slot, whether the pending
  /// speculative batch chained its rows, and whether a failed chained pass
  /// left the layers inconsistent (Executor::MaterializeGdn and chained
  /// passes refuse until DropGdnChain). Mutable: const readers (snapshots,
  /// captures) apply the chain, possibly from another thread, under
  /// gdn_chain_mutex_.
  mutable std::mutex gdn_chain_mutex_;
  mutable std::uint32_t chain_start_{0};
  mutable std::uint32_t chain_rows_{0};
  mutable std::uint32_t chain_round_{0};
  mutable bool chain_spec_{false};
  mutable bool chain_broken_{false};
  /// Forgets the chain, for writers that overwrite every state (reset,
  /// restores). The ring keeps its addresses.
  void DropGdnChain() const noexcept;
  MtpState mtp_;
  Control* control_{nullptr};
  std::uint32_t blocks_{0};  ///< host shadow of Control::blocks
  /// Captured decode graphs by batch shape, and the shapes that ran eagerly
  /// once (the GEMM tier's arena must be grown before capture).
  std::unordered_map<std::uint64_t, hipGraphExec_t> graphs_;
  std::unordered_set<std::uint64_t> warmed_;
  std::vector<void*> allocations_;
  std::size_t allocated_bytes_{0};
  std::size_t rollback_bytes_{0};
  std::function<bool()> is_cancelled_;
  std::vector<float*> rollback_allocations_;
  std::uint32_t rollback_depth_{0};
  void TrimRollback(std::uint32_t depth) noexcept;
  mutable std::shared_ptr<SnapshotRegistry> snapshots_;
  mutable std::shared_ptr<const SnapshotLineage> snapshot_lineage_;
  mutable std::uint32_t snapshot_position_{0};
  mutable std::uint32_t snapshot_mtp_position_{0};
  void PreserveSnapshots(std::uint32_t position,
                         std::uint32_t mtp_position) const;
};

/// A frozen mutable frontier with append-only caches owned by its live session.
/// It is consumed before another forward can reuse the checkpoint arena.
struct PrefillCheckpoint {
  ~PrefillCheckpoint();
  std::unique_ptr<Session> state;
  Session* source = nullptr;
  std::uint32_t tokens = 0;
  std::uint32_t hidden_rows = 0;
  std::vector<float> logits;
};

/// Runs the trunk graph on the GPU for one session at a time. Buffers are
/// sized once for `max_batch` tokens; longer prompts are fed in chunks.
class Executor {
public:
  struct Options {
    /// Rows every pass may take: its scratch is allocated for the
    /// executor's life. Wider passes need wide_batch.
    std::uint32_t max_batch{1};
    /// Rows of a wide prompt pass (upstream #1265), whose second set of row
    /// buffers is mapped only while AcquireWidePasses() holds it. Zero (or at
    /// most max_batch), or a device without virtual memory management,
    /// leaves every pass at max_batch rows.
    std::uint32_t wide_batch{0};
    /// Rows of logits (and hidden states) a Forward call may return.
    std::uint32_t max_logit_rows{1};
    /// Longest speculative batch; bounds the recurrent snapshot storage.
    std::uint32_t max_speculative{1};
    /// Largest session context. Zero selects the native context; values
    /// above it require YaRN (Config::MaxContextLength()).
    std::uint32_t max_context{0};
    /// Trunk attention K/V as KVarN records of width kvarn_bits (4, 6 or 8)
    /// with token-major values (plan/exl3/archive/F1-KVARN-DESIGN.md); the
    /// MTP layer stays FP16.
    bool kvarn{false};
    int kvarn_bits{4};
    /// Recurrent state storage (`--recurrent-state`): FP32, or FP16 rounded
    /// once per pass (kernels.hpp GdnStateFormat). Snapshots, rewind points
    /// and continuation payloads carry the same format.
    GdnStateFormat recurrent_state{GdnStateFormat::kFp32};
    /// Layers whose output a DFlash-2 drafter reads (target_layer_ids,
    /// ascending); empty without a drafter. Passes of speculative sessions
    /// capture them (DFlashTaps()).
    std::vector<std::uint32_t> dflash_layers;
    /// Rows of the tap buffer: a pass keeps its last dflash_rows rows (a
    /// drafter attends one window), a batch all of its rows.
    std::uint32_t dflash_rows{0};
  };

  ~Executor();
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
  /// The DFlash-2 taps of the last pass that captured them, on the device:
  /// buffer row r holds pass row DFlashTapFirstRow() + r as
  /// [dflash_layers][hidden] floats (HcStreamMean of the layer output).
  /// Valid until the next pass; DFlashTapRows() rows, zero when none.
  [[nodiscard]] const float* DFlashTaps() const noexcept {
    return dflash_taps_;
  }
  [[nodiscard]] std::uint32_t DFlashTapFirstRow() const noexcept {
    return dflash_tap_first_;
  }
  [[nodiscard]] std::uint32_t DFlashTapRows() const noexcept {
    return dflash_tap_rows_;
  }
  /// Bytes of the tap buffer (zero without a drafter).
  [[nodiscard]] std::size_t DFlashTapBytes() const noexcept {
    return dflash_taps_ == nullptr ? 0
                                   : std::size_t{options_.dflash_rows} *
                                         options_.dflash_layers.size() *
                                         config().hidden_size * sizeof(float);
  }
  /// Allocates the device direction table: `profile_rows` rows for profile
  /// directions, then kAbliterationUnionRows union rows when `unions`, and
  /// the detector buffers when `detectors`. Call once, before any session
  /// exists.
  bool ReserveAbliteration(std::size_t profile_rows, bool unions,
                           bool detectors, std::string* error);
  /// A table of `profiles` (load order): profiles of the current table keep
  /// their rows and column; others get free rows (and a column with a
  /// trigger) and are uploaded now. Not published. Throws
  /// std::invalid_argument for a profile of another geometry,
  /// std::length_error when the reserved rows or columns are exhausted
  /// (older tables still in use hold them) and std::runtime_error when the
  /// upload fails. Call between passes.
  [[nodiscard]] std::shared_ptr<AbliterationTable> PrepareAbliteration(
      const AbliterationProfileSet& profiles) const;
  /// Makes `table` the one new requests snapshot, and scores its detectors
  /// (with those of older tables still allocated) from the next pass on.
  /// Call between passes, on the thread running them.
  void PublishAbliteration(std::shared_ptr<const AbliterationTable> table);
  /// The current table; null before any profile was loaded or reserved.
  [[nodiscard]] std::shared_ptr<const AbliterationTable> Abliteration() const;
  /// Rows reserved for the orthonormalized unions of combined profiles,
  /// shared by reference count (AcquireUnion/ReleaseUnion).
  static constexpr std::uint32_t kAbliterationUnionRows = 256;
  /// Several profiles ON together: the weighted device blocks of
  /// PlanAbliteration (qwen::kAbliterationWeightedBit, one strength per
  /// direction and site) for the suppression profiles, each
  /// kAbliterationWeightedWords long, with union bases uploaded into
  /// reference-counted rows the session then holds (`unions`); then one
  /// block per additive profile (R5), added at its sites after the
  /// suppression. Fills `words`, each site's suppression block (`sites`), the
  /// first additive block and each site's mask of additive blocks.
  void CombineAbliterationBlocks(
      std::span<const qwen::AbliterationSettings* const> parts,
      const AbliterationTable& table, std::vector<float>* words,
      std::vector<std::int16_t>* sites, std::vector<std::string>* unions,
      std::uint32_t* add_first, std::vector<std::uint8_t>* add_sites) const;
  /// The first row of the union basis `key`, uploading it on first use; each
  /// call takes one reference. Throws std::runtime_error when the reserved
  /// rows are exhausted.
  std::uint32_t AcquireUnion(const std::string& key,
                             std::span<const float> basis) const;
  void ReleaseUnion(const std::string& key) const noexcept;
  /// Whether `plan`'s union bases fit now: cached ones or free rows (a
  /// check before admission; a later admission can still take the rows).
  [[nodiscard]] bool UnionRowsAvailable(const AbliterationPlan& plan) const;
  [[nodiscard]] bool HasDetectors() const noexcept {
    return !scored_detectors_.empty();
  }
  /// Uploads every adapter of `registry` (adapt::LoraRegistry, resolved on
  /// AdaptationSchemaFor) as F16 halves, one device slot per (adapter,
  /// matrix), and the delta scratch. Call once, before any session exists.
  bool UploadLoras(std::shared_ptr<const adapt::LoraRegistry> registry,
                   std::string* error);
  /// The uploaded adapters; null without any.
  [[nodiscard]] const adapt::LoraRegistry* Loras() const noexcept;
  /// `session`'s output-head LoRA delta on `rows` full-vocabulary logit
  /// rows ([rows][vocab]) from their head input rows x ([rows][hidden]) on
  /// stream(): the DFlash-2 drafter scores with this model's head. Nothing
  /// is launched when the session adapts no head.
  bool AddHeadLora(const Session& session, const float* x, float* logits,
                   std::uint32_t rows, std::string* error) const {
    return HeadLora(session, x, logits, rows, error);
  }
  /// Whether `session` adapts the output head (AddHeadLora launches).
  [[nodiscard]] bool AdaptsHead(const Session& session) const noexcept;
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  [[nodiscard]] static std::unique_ptr<Executor> Create(
      const DeviceModel& model, NgramTable* ngram, Options options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      core::SessionMode mode, std::uint32_t max_context,
      std::string* error_msg = nullptr,
      std::shared_ptr<hip::KvBlockPool> pool = {}) const;
  [[nodiscard]] hip::KvBlockGeometry KvGeometry(core::SessionMode mode,
                                                std::uint32_t context) const;
  /// KVarN sessions: plans a forward over rows [start, start + n) and
  /// quantizes the groups it needs before running (KvarnPass), then records
  /// the tail after it, quantizing a group that ends exactly at the new
  /// position so a snapshot's records always end at the group floor.
  [[nodiscard]] bool PlanKvarn(Session& session, std::uint32_t start,
                               std::uint32_t n, std::string* error_msg) const;
  [[nodiscard]] bool FinishKvarn(Session& session,
                                 std::string* error_msg) const;
  /// Quantizes groups [first, first + groups) of every attention layer from
  /// the session's FP16 tail ring.
  void FlushKvarnGroups(const Session& session, std::uint32_t first,
                        std::uint32_t groups) const;
  [[nodiscard]] bool EnsureRollback(Session& session, std::uint32_t depth,
                                    std::string* error_msg) const;
  [[nodiscard]] std::size_t SessionBytes(
      core::SessionMode mode, std::uint32_t max_context,
      std::uint32_t rollback_depth) const noexcept;
  [[nodiscard]] std::size_t DeferredScratchBytes() const;

  enum class ForwardMode { kDecode, kVerify, kPrefill };
  [[nodiscard]] std::unique_ptr<PrefillCheckpoint> MakePrefillCheckpoint(
      Session& session, std::span<const std::int32_t> tokens,
      std::uint32_t prefix, std::string* error_msg) const;
  /// Rows an in-pass checkpoint may leave after its boundary: a short
  /// assistant suffix (eight rows) plus the compress ratio less one, by
  /// which a four-token-aligned boundary can fall back.
  [[nodiscard]] std::uint32_t PrefillCheckpointTail() const noexcept;

  /// Appends `tokens` (at most max_batch) to the session and returns the
  /// logits of the last `n_logits` tokens in `logits` (n_logits * vocab
  /// floats, host memory). A null `logits` keeps the rows on the GPU for
  /// verification. The final wide residual of those tokens stays on
  /// the device for MtpForward. kVerify permits Rollback (at most
  /// max_speculative rows). kPrefill uses consistent prompt arithmetic at
  /// every chunk width. A kPrefill call may name the `next` chunk of the same
  /// prompt: once its own n-gram rows have arrived it starts reading the
  /// next chunk's, so that read overlaps this chunk's layers. The rows are
  /// used only if the next batch has exactly those tokens.
  [[nodiscard]] bool Forward(Session& session,
                             std::span<const std::int32_t> tokens,
                             std::uint32_t n_logits, float* logits,
                             ForwardMode mode, std::string* error_msg,
                             PrefillCheckpoint* checkpoint = nullptr,
                             std::span<const std::int32_t> next = {}) const;

  /// Rows a scoring pass (ForwardScoreRows) may return logits for. Kept
  /// apart from max_logit_rows, which also bounds speculative verification.
  static constexpr std::uint32_t kScoreRows = 256;
  [[nodiscard]] std::uint32_t max_score_rows() const noexcept {
    return std::min(kScoreRows, options_.max_batch);
  }
  /// A kPrefill Forward of `tokens` (at most max_batch()) whose last
  /// targets.size() rows (at most max_score_rows(), may be zero) each score
  /// their target token: `results` points at one ScoredLogprob per row (the
  /// raw log-softmax at the target, ScoreLogprobs) in executor-owned pinned
  /// memory, valid until the next scoring pass. With `last_logits`, the last
  /// row's full logits (vocab floats) are copied there too. The head output,
  /// targets and results are allocated on the first call (about 1 MB per
  /// head row) and are not part of DeferredScratchBytes, so serving budgets
  /// stay as they were for servers that never score.
  /// One session's rows in a scoring pack: its next `tokens` and the target
  /// token of each of their last targets.size() rows.
  struct ScorePackItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    std::span<const std::int32_t> targets;
  };
  static constexpr std::uint32_t kScorePackSessions = 32;
  /// Prompt (kPrefill) rows of up to kScorePackSessions sessions in one
  /// pass, at most max_batch() rows in all. Row-wise work (embedding, routed
  /// and shared experts, output head) runs once over every row, so the
  /// expert weights stream once for the pack; each session's mixers,
  /// attention or GatedDeltaNet, PLE and combines (with its abliteration)
  /// run on its own rows and state, as a single-session prefill of those
  /// rows would. The draft block is not run: the caller must reset the
  /// sessions before decoding from them. KVarN and image sessions are
  /// refused. Any member's cancellation, checked before the pass and at
  /// every layer, fails the pack. A failure may leave every session partly
  /// advanced; Session::ScoreBatch then scores each request on its own, so
  /// only the cancelled one fails.
  /// `results` then points at every item's scored rows in item order
  /// (ScoredLogprob, pinned, valid until the next scoring pass).
  [[nodiscard]] bool ForwardScorePack(std::span<const ScorePackItem> items,
                                      std::span<const ScoredLogprob>* results,
                                      std::string* error_msg) const;
  [[nodiscard]] bool ForwardScoreRows(Session& session,
                                      std::span<const std::int32_t> tokens,
                                      std::span<const std::int32_t> targets,
                                      std::span<const ScoredLogprob>* results,
                                      float* last_logits,
                                      std::string* error_msg) const;

  /// Quality-probe replay of the last Forward's output head, with the same
  /// batch width and requested tail. Call immediately after an AR Forward,
  /// before any other executor operation reuses scratch. Does not advance
  /// session state. `logits` must have n_logits * vocab elements. The base
  /// head only: no session's LoRA delta is added.
  [[nodiscard]] bool ReplayOutputHead(std::uint32_t batch_rows,
                                      std::span<float> logits,
                                      std::string* error_msg) const;

  struct BatchItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    bool speculative;
  };
  /// Packs independent decode chains for shared projections. Every chain
  /// keeps its own recurrent/KV state and the decode arithmetic (<=8 rows).
  /// Logit rows remain in batch order until SelectBatchLogits is called.
  [[nodiscard]] bool ForwardBatch(std::span<const BatchItem> items,
                                  std::string* error_msg) const;
  [[nodiscard]] bool SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                       float* logits,
                                       std::string* error_msg) const;
  /// Rows a single session may verify at once when every proposal after the
  /// anchor is copied from its history (ForwardWide), or 0 without MTP.
  static constexpr std::uint32_t kWideRows = 64;
  /// Rows of one wide segment: the ordinary verifier's batch rows.
  static constexpr std::uint32_t kWideSegmentRows = 8;
  /// Segment 0 uses the session's rollback rows, so the verifier width must
  /// be exactly one segment (kWideSegmentRows).
  [[nodiscard]] std::uint32_t max_copy_rows() const noexcept {
    return has_mtp() && options_.max_speculative == kWideSegmentRows
               ? std::min({kWideRows, options_.max_batch,
                           8 * std::min(8U, options_.max_logit_rows),
                           copy_rows_cap_})
               : 0;
  }
  /// Caps max_copy_rows() before any session is created, so the wide
  /// verification scratch fits beside the configured sessions.
  void LimitCopyRows(std::uint32_t rows) noexcept { copy_rows_cap_ = rows; }
  /// Allocates the decode batch buffers and the wide verification scratch
  /// for max_copy_rows() now, so that no later decode, verification or wide
  /// pass allocates them; DeferredScratchBytes drops by the batch logits and
  /// wide segment bytes it allocates. Call after LimitCopyRows, before
  /// decoding. Without it the passes allocate on first use.
  [[nodiscard]] bool ReserveDecodeScratch(std::string* error_msg) const;
  /// Whether a sampled verification of `rows` rows can stay compact.
  [[nodiscard]] static bool CanCompactWideVerification(
      const sampling::SamplerState& sampler, std::size_t rows);
  /// Verifies one session's chain of up to max_copy_rows() tokens in one
  /// pass. The shared projections, routed experts and head read their
  /// weights once for every row (the decode batch route); the recurrent
  /// state, attention and PLE run as consecutive segments of at most eight
  /// rows, so every row has the arithmetic of consecutive ordinary
  /// verifications. Logit rows are selected as after ForwardBatch, and
  /// Rollback() cuts the chain back to any kept prefix.
  [[nodiscard]] bool ForwardWide(Session& session,
                                 std::span<const std::int32_t> tokens,
                                 std::string* error_msg) const;
  /// Moves kept trunk hidden row `row` to row 0 (the draft block caught up
  /// to it, so the rows before it are no longer needed).
  [[nodiscard]] bool KeepHiddenRow(Session& session, std::uint32_t row,
                                   std::string* error_msg) const;
  [[nodiscard]] bool ReadVerificationRows(std::uint32_t row,
                                          std::span<float> logits,
                                          std::string* error_msg) const;

  /// Keeps the first `keep` (1..n) tokens of the last speculative batch and
  /// discards the rest. If `logits` is supplied, copies the kept frontier
  /// into it using the same synchronization as rollback.
  [[nodiscard]] bool Rollback(Session& session, std::uint32_t keep,
                              std::string* error_msg,
                              float* logits = nullptr) const;
  /// Where MaterializeGdn applies a chain: on the executor stream, ordered
  /// before the caller's next pass on it (no wait), or, for an idle session
  /// read on other streams (snapshots, continuation captures, possibly from
  /// another thread while a peer records a graph on the executor stream), on
  /// a stream of its own, waited for.
  enum class MaterializeOn : std::uint8_t { kStream, kIdle };
  /// Stores the chained recurrent state (Session::chain_rows_) of every
  /// linear layer. Every reader of the states or convolution histories other
  /// than a chained decode Forward calls this first. False with an error
  /// while the pending speculative batch is chained or after a failed
  /// chained pass.
  [[nodiscard]] bool MaterializeGdn(const Session& session,
                                    std::string* error_msg,
                                    MaterializeOn on) const;

  /// Runs the draft block over `tokens` (at most max_batch) at the session's
  /// MTP position. The hidden input of token i is the trunk residual of row
  /// `hidden_row + i` of the last Forward batch, or, with hidden_row < 0
  /// (single token), the draft block's own residual from the previous call.
  /// Only requested outputs are computed. Production requests a greedy
  /// token or compact candidate logits. Catch-up skips the output head
  /// when only the draft state is needed.
  struct MtpOutput {
    std::int32_t* token{nullptr};
    MtpCandidateLogits* candidates{nullptr};
    MtpTrace* trace{nullptr};  ///< final-row diagnostic; disables graph capture
    /// Prefill and headless steps need only persistent KV. A full forward with
    /// known trunk hidden rows is required before heads/recursive proposals.
    bool kv_only{false};
    /// Draft through the small head (the output() prefix plus the
    /// session's draft table) when the model has one.
    bool draft_subset{false};
    /// A greedy small-head draft that reads only the argmax and candidates
    /// near it (MtpConfidenceRuleApplies, no Han/logit-bias rerank) may
    /// score the prefix through the copy's two-bit sketch (DraftLogits).
    /// Serial drafts only: MtpHeads ignores it.
    bool sketch{false};
  };
  struct MtpHeadItem {
    Session* session;
    MtpOutput output;
  };
  struct MtpBatchItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    std::int32_t hidden_row;
    bool kv_only{false};
  };
  /// Copies output() rows `ids` into the session's draft table from slot
  /// `first` on. Enqueued on stream(); never during graph capture.
  [[nodiscard]] bool AppendDraftRows(Session& session, std::uint32_t first,
                                     std::span<const std::int32_t> ids,
                                     std::string* error_msg) const;
  /// Empties the session's draft table from slot `first` on.
  [[nodiscard]] bool ClearDraftRows(Session& session, std::uint32_t first,
                                    std::string* error_msg) const;
  /// Runs independent short predictor chains with shared projections and
  /// private attention caches, positions and carried hidden states.
  [[nodiscard]] bool MtpForwardBatch(std::span<const MtpBatchItem> items,
                                     std::string* error_msg) const;
  /// Test statistic: MtpForwardBatch cohorts that mixed two or more KV-only
  /// catch-ups with sessions that also propose, counted once per validated
  /// top-level call whether or not the model splits it.
  [[nodiscard]] std::uint64_t MixedKvOnlyCohorts() const noexcept {
    return mixed_kv_only_cohorts_.load(std::memory_order_relaxed);
  }
  /// Projects each session's carried draft hidden state with shared weights.
  [[nodiscard]] bool MtpHeads(std::span<const MtpHeadItem> items,
                              std::string* error_msg) const;
  [[nodiscard]] bool MtpForward(Session& session,
                                std::span<const std::int32_t> tokens,
                                std::int32_t hidden_row, MtpOutput output,
                                std::string* error_msg,
                                const float* hidden_source = nullptr) const;
  /// Leading kept trunk rows, for independent predictor qualification.
  [[nodiscard]] bool CopyTrunkHidden(const Session& session,
                                     std::span<float> hidden,
                                     std::string* error_msg) const;

  /// Greedy verification keeps full logit rows on the GPU, including penalties.
  [[nodiscard]] bool GreedyMtpPredictions(
      std::span<ArgmaxCandidate> predictions,
      const sampling::SamplerState& sampler,
      std::span<const std::int32_t> drafts, std::string* error_msg) const;
  [[nodiscard]] static bool CanCompactMtpVerification(
      const sampling::SamplerState& sampler);
  /// Candidate spans remain valid until this executor next verifies a
  /// request. One transfer serves all rows; no full CPU rows are reconstructed.
  [[nodiscard]] bool SampledMtpCandidates(
      std::span<std::span<const sampling::LogitCandidate>> rows,
      const sampling::SamplerState& sampler,
      std::span<const std::int32_t> drafts, std::string* error_msg) const;

  /// A session's complete context as one host byte payload: recurrent and
  /// PLE state, KV and indexer caches up to the position, and the draft
  /// block's caches plus the `hidden_rows` most recent kept trunk rows.
  /// The payload restores into any session of this executor whose context
  /// holds the position; the pending speculative batch must be empty.
  struct SnapshotInfo {
    std::uint32_t position{0};
    std::uint32_t hidden_rows{0};
  };
  [[nodiscard]] std::uint64_t SnapshotBytes(const Session& session,
                                            std::uint32_t hidden_rows) const;
  [[nodiscard]] std::uint64_t PrefillCheckpointBytes(
      const Session& session, std::uint32_t position) const;
  [[nodiscard]] bool SaveSnapshot(
      const Session& session, std::uint32_t hidden_rows,
      std::span<std::uint8_t> payload, std::string* error_msg,
      std::shared_ptr<SnapshotState>* deferred = nullptr,
      std::shared_ptr<void> storage = {}) const;
  /// Reuse at most the rollback rows needed by the restored operation;
  /// restoration never grows scratch. Callers derive this bound from the
  /// restored policy (or the concrete verifier width in a diagnostic).
  [[nodiscard]] bool RestoreSnapshot(
      Session& session, std::span<const std::uint8_t> payload,
      SnapshotInfo* info, std::string* error_msg, std::uint32_t next_drafts = 0,
      const SnapshotState* deferred = nullptr) const;

  /// Rewinds the draft block's own context.
  void MtpRewind(Session& session, std::uint32_t position) const {
    if (session.continuation_hooks_ && position < session.mtp_.position)
      session.continuation_hooks_->BeforeWrite(
          true, position, session.mtp_.position,
          std::min(session.mtp_.blocks, position / config().compress_ratio),
          session.mtp_.blocks);
    if (session.mtp_.position != position)
      session.mtp_.residual_valid = false;
    session.mtp_.position = position;
    session.mtp_.blocks =
        std::min(session.mtp_.blocks, position / config().compress_ratio);
  }
  [[nodiscard]] std::uint32_t MtpPosition(
      const Session& session) const noexcept {
    return session.mtp_.position;
  }

  [[nodiscard]] const Config& config() const noexcept {
    return model_->config();
  }
  /// The config-level kernel routes, decided once by Create
  /// (route::RoutePolicyFor). Shape-level predicates stay calls.
  [[nodiscard]] const route::RoutePolicy& routes() const noexcept {
    return routes_;
  }
  [[nodiscard]] std::uint32_t max_batch() const noexcept {
    return options_.max_batch;
  }
  /// Rows of a wide pass; zero when wide passes are unavailable
  /// (wide_unavailable() says why).
  [[nodiscard]] std::uint32_t wide_batch() const noexcept {
    return wide_pass_rows_;
  }
  [[nodiscard]] const std::string& wide_unavailable() const noexcept {
    return wide_unavailable_;
  }
  /// The load-time decode overlap measurement (CalibrateDecodeOverlap):
  /// whether 1-8-row decode passes overlap the Q8_0 shared expert and
  /// prefetch weights, and each layout's fastest one-row pass over the
  /// measured layers (0 when nothing was measured).
  struct DecodeOverlapCalibration {
    bool measured{false};
    bool overlap{false};
    bool prefetch{false};
    double serial_ms{0};
    double overlap_ms{0};
  };
  [[nodiscard]] DecodeOverlapCalibration decode_overlap_calibration()
      const noexcept {
    return {overlap_serial_ms_ > 0, decode_overlap_, decode_prefetch_,
            overlap_serial_ms_, overlap_overlapped_ms_};
  }
  /// Rows one pass may take now: wide_batch while the wide scratch is
  /// mapped, otherwise max_batch.
  [[nodiscard]] std::uint32_t pass_rows() const noexcept {
    return WidePassesMapped() ? wide_pass_rows_ : options_.max_batch;
  }
  [[nodiscard]] bool WidePassesMapped() const noexcept;
  /// Bytes the wide scratch maps; zero when wide passes are unavailable.
  [[nodiscard]] std::size_t WidePassBytes() const noexcept;
  struct WideDecision {
    bool mapped{false};
    /// Empty when mapped or already mapped; otherwise why not.
    std::string refused;
    std::size_t bytes{0};
    /// Device and host memory seen by the decision, and the mapping time.
    std::size_t device_free{0};
    std::uint64_t host_available{0};
    double map_ms{0};
    bool was_mapped{false};
  };
  /// Maps the wide pass scratch when the device heap and the host can spare
  /// it beyond a fixed floor (`host_available`: the host's available bytes
  /// now). Never evicts or waits for memory. `mapped` when wide passes may
  /// run.
  [[nodiscard]] WideDecision AcquireWidePasses(
      std::uint64_t host_available) const;
  /// Returns the wide scratch to the driver after the stream drains. A
  /// no-op (zero) while a wide pass runs or nothing is mapped; otherwise the
  /// bytes unmapped.
  std::size_t ReleaseWidePasses() const;
  [[nodiscard]] std::uint32_t max_speculative() const noexcept {
    return options_.max_speculative;
  }
  [[nodiscard]] bool has_mtp() const noexcept { return model_->has_mtp(); }
  /// Speculative chains verify here: an MTP predictor or a DFlash-2 drafter
  /// (Options::dflash_layers) proposes them.
  [[nodiscard]] bool verifies_drafts() const noexcept {
    return has_mtp() || !options_.dflash_layers.empty();
  }
  /// Whether trunk K/V are KVarN records (width Options::kvarn_bits).
  [[nodiscard]] bool kvarn() const noexcept { return options_.kvarn; }
  [[nodiscard]] GdnStateFormat state_format() const noexcept {
    return options_.recurrent_state;
  }
  /// Bytes of one linear layer's recurrent state in state_format().
  [[nodiscard]] std::size_t GdnStateBytes() const noexcept;

  /// Host-only estimate of the disjoint persistent bucket slabs. Zero means
  /// invalid geometry (error_msg explains); excludes existing stage gate/up,
  /// s_.down_e and the decode path's 64 * used exponents. Uses a 64-row tile.
  [[nodiscard]] static std::size_t EstimateExl3PrefillScratchBytes(
      const Config& config, std::uint32_t rows,
      std::string* error_msg = nullptr);
  [[nodiscard]] std::size_t exl3_prefill_scratch_bytes() const noexcept {
    return exl3_prefill_scratch_bytes_;
  }

  /// Opt-in operator/profiling diagnostics, following MtpTrace's eager path.
  /// No production caller enables this implicitly. Counts cover the whole
  /// executor/cohort; the engine supplies actual committed/proposed tokens
  /// after acceptance, stops and cancellation, including copied proposals.
  struct MtpCycleDiagnostics {
    std::uint64_t committed_tokens{0}, drafts{0}, verify_rows{0};
    /// One routed MLP tile (all three projections), summed over layers.
    std::uint64_t expert_tile_reads{0};
    /// False if a reference/bucket-prefill route ran without eight-row tiles.
    bool expert_tile_reads_complete{true};
    /// 128-column draft-head segments actually projected, including prefix.
    std::uint64_t head_segments{0}, catch_up_rows{0};
    /// Rows that entered the cache-only branch, rather than a full body.
    std::uint64_t cache_only_rows{0};
    /// Routed prefill rows and actual 64-row expert buckets, across layers.
    std::uint64_t prefill_expert_rows{0}, prefill_expert_buckets{0};
    /// Decode/verify assignments sent through the allocated scaled-down path
    /// (which can still select widened fallback for an unsafe row).
    std::uint64_t scaled_down_rows{0};
    /// Dense compressed prefill input rows (summed over projections), and
    /// actual grouped rotation/GEMM calls. Plain prefill rows counted
    /// separately.
    std::uint64_t prefill_dense_rows{0}, prefill_dense_rotation_groups{0},
        prefill_dense_gemm_groups{0}, prefill_plain_rows{0};
    /// Of prefill_dense_rotation_groups, those whose input the producer
    /// epilogue had already rotated (no rotation launched).
    std::uint64_t prefill_dense_prerotated{0};
    /// Prefill forks actually queued for the shared MLP.
    std::uint64_t prefill_shared_overlaps{0};
    /// Plain prefill rows using FP16 WMMA, including singleton/tail chunks.
    std::uint64_t prefill_plain_half_rows{0};
    /// Exclusive call wall times. draft_ms/catch_up_ms include inline heads;
    /// head_ms covers standalone MtpHeads. Diagnostic count downloads and
    /// synchronization are included; use an uninstrumented run for speed.
    double target_ms{0}, draft_ms{0}, head_ms{0}, catch_up_ms{0}, wall_ms{0};
  };
  [[nodiscard]] bool BeginMtpCycleDiagnostics(std::string* error_msg) const;
  [[nodiscard]] bool EndMtpCycleDiagnostics(std::uint64_t committed_tokens,
                                            std::uint64_t drafts,
                                            MtpCycleDiagnostics* output,
                                            std::string* error_msg) const;

private:
  Executor() = default;
  /// Allocation of profile direction rows and detector columns
  /// (executor.cpp); leases in AbliterationTable give them back.
  struct AbliterationPool;
  std::shared_ptr<AbliterationPool> abliteration_pool_;
  mutable std::mutex abliteration_table_mutex_;
  std::shared_ptr<const AbliterationTable> abliteration_table_;
  /// Dynamic-abliteration detectors (profiles with `trigger`): each
  /// allocated column c with its layer; detector c reads direction row c of
  /// detector_directions_ and writes score column c. Set by
  /// PublishAbliteration, on the thread running passes; a change bumps
  /// detector_generation_, so recorded graphs (which captured the list) are
  /// recorded again.
  struct Detector {
    std::uint32_t column;
    std::uint32_t layer;
  };
  std::vector<Detector> scored_detectors_;
  std::uint64_t detector_generation_{0};
  float* detector_directions_{nullptr};
  /// [max_batch][kDetectorColumns] scores of the last pass, and its pinned
  /// host copy (downloaded with the pass's logits, no extra sync).
  float* detector_scores_{nullptr};
  float* detector_scores_host_{nullptr};
  mutable std::uint64_t detector_passes_{0};
  /// Whether `session`'s passes score detectors now: detection set, OFF,
  /// detectors loaded and not a scoring pass.
  [[nodiscard]] bool Detects(const Session& session) const noexcept {
    return session.detect_ && !session.abliteration_ &&
           !scored_detectors_.empty() && !score_pass_;
  }
  /// Launches the detectors of `layer` on `rows` residual rows at `res`,
  /// writing score rows [first, first + rows).
  void ScoreDetectors(std::uint32_t layer, const float* res,
                      std::uint32_t first, std::uint32_t rows) const;
  /// Queues the download of score rows [0, rows) (with the pass's logits).
  [[nodiscard]] bool DownloadDetectorScores(std::uint32_t rows,
                                            std::string* error) const;
  /// After the pass synchronized: keeps score rows [first_row, first_row +
  /// rows) as `session`'s last pass, row 0 at token `first_position`.
  void KeepDetectorScores(Session& session, std::uint32_t first_row,
                          std::uint32_t rows, std::uint32_t first_position,
                          bool prefill) const;
  /// The uploaded LoRA adapters (UploadLoras); null without any.
  struct LoraDevice;
  std::shared_ptr<LoraDevice> lora_;
  /// Fills `device`'s per-matrix layer/role and its device tensor hooks
  /// from the uploaded layers; fails when an adapted matrix has no device
  /// tensor of its geometry.
  bool BindLoraHooks(LoraDevice& device, std::string* error) const;
  /// `session`'s words for adapted matrix `matrix` (LoraDevice::matrices
  /// index), or null when the session does not adapt it.
  [[nodiscard]] const LoraWord* LoraWords(const Session& session,
                                          int matrix) const noexcept;
  /// One destination of a matrix's LoRA delta: y[row][c] += delta of B row
  /// map[c] (negative skips) or col_base + c, for c in [0, cols).
  /// y_half (when set, F16 rows) replaces y.
  struct LoraColumns {
    float* y;
    std::uint32_t ldy;
    std::uint32_t cols;
    const std::int32_t* map;
    std::uint32_t col_base;
    __half* y_half{nullptr};
  };
  /// A hook's input rows: F32, or (f16 set) the F16 rows a route staged.
  struct LoraInput {
    const float* f32;
    const __half* f16;
    [[nodiscard]] LoraInput Offset(std::size_t elements) const noexcept {
      return {f32 != nullptr ? f32 + elements : nullptr,
              f16 != nullptr ? f16 + elements : nullptr};
    }
  };
  /// adapt::AfterMatrix: adds adapted matrix `matrix`'s stacked deltas of the
  /// input rows x ([rows][ldx], plain basis) to every destination, rows
  /// grouped by `spans` (end rows count from x's first row; null words leave
  /// rows unchanged). One shrink and one expand per destination for every
  /// LoraDevice::t_rows rows; nothing is launched when no span carries
  /// words. `row_map` (LoraRows) picks each row's x row and expert pair;
  /// chunks then start at multiples of its x_div. With a row list, spans
  /// count source rows and chunks move through the list.
  bool AfterMatrix(int matrix, std::span<const LoraSpan> spans, const float* x,
                   std::uint32_t ldx, std::uint32_t rows,
                   std::span<const LoraColumns> columns, std::string* error,
                   LoraRows row_map = {}) const;
  bool AfterMatrix(int matrix, std::span<const LoraSpan> spans, LoraInput x,
                   std::uint32_t ldx, std::uint32_t rows,
                   std::span<const LoraColumns> columns, std::string* error,
                   LoraRows row_map = {}) const;
  /// The output head's delta on `rows` full-vocabulary logit rows
  /// ([rows][vocab]) of `session` from its head input rows `x`.
  bool HeadLora(const Session& session, const float* x, float* logits,
                std::uint32_t rows, std::string* error) const;
  /// The same over head rows [first_row, first_row + rows) of a pass of
  /// several sessions: `spans` holds each session's end row counted from
  /// the pass's row 0 (any number of sessions); x and logits point at
  /// first_row.
  bool HeadLoraRows(
      std::span<const std::pair<std::uint32_t, const Session*>> spans,
      std::uint32_t first_row, const float* x, float* logits,
      std::uint32_t rows, std::string* error) const;
  /// A small-head draft row ([prefix][kMtpDraftExtraRows], DraftLogits):
  /// the prefix columns read B rows 0.., the table columns the session's
  /// draft IDs (empty slots skipped).
  bool DraftHeadLora(const Session& session, const float* x, float* logits,
                     std::string* error) const;

  // The after-matrix hooks of the layer matrices (host.md 3.2.4). A pass
  // names its sessions' rows (LoraPassScope); the outermost projection call
  // (Dense, DenseBatch, Exl3Group, Exl3DensePrefill, DenseSharedSlices) then
  // adds the deltas of every adapted matrix it computed from its plain F32
  // input rows, and the routed experts add theirs per assignment
  // (LoraAfterExperts). The route rules (route::LoraAllows through
  // LoraAllows below) keep fused routes from hiding an adapted matrix's
  // input or output. Without a scope, or when no session of the pass adapts
  // a layer matrix, nothing is launched and every rule allows its route.
  using LoraPassSpan = std::pair<std::uint32_t, const Session*>;
  static constexpr std::size_t kMaxLoraPassSpans = kScorePackSessions;
  struct LoraPassRows {
    /// Each session's end row, counted from the pass's row 0.
    std::array<LoraPassSpan, kMaxLoraPassSpans> spans{};
    std::uint32_t count{0};
    /// The pass row of the current projection's row 0 (LoraRowScope).
    std::uint32_t row_offset{0};
    /// Whether any session of the pass adapts a layer matrix.
    bool active{false};
  };
  mutable LoraPassRows lora_pass_;
  /// The union of the pass's adapted roles per layer ([num_layers + 1], the
  /// MTP block last), and of its adapted matrices (LoraDevice::matrices order).
  mutable std::vector<route::AdaptedRoles> lora_pass_roles_;
  mutable std::vector<bool> lora_pass_matrices_;
  /// Nesting depth of the hooked projection calls (LoraNest).
  mutable int lora_depth_{0};
  /// Opens a pass over `spans` (any number up to kMaxLoraPassSpans) and
  /// restores the enclosing one on destruction.
  class LoraPassScope {
  public:
    LoraPassScope(const Executor& executor,
                  std::span<const LoraPassSpan> spans);
    /// One session's pass over all of its rows.
    LoraPassScope(const Executor& executor, const Session& session);
    ~LoraPassScope();
    LoraPassScope(const LoraPassScope&) = delete;
    LoraPassScope& operator=(const LoraPassScope&) = delete;

  private:
    const Executor& executor_;
    LoraPassRows saved_;
    std::vector<route::AdaptedRoles> saved_roles_;
    std::vector<bool> saved_matrices_;
  };
  /// Within an open pass: the hooks and the route rules see only
  /// `session` (every row of the call belongs to it), so an unadapted
  /// session's stretch keeps every route. For the per-session stretches of
  /// a batch.
  class LoraSessionScope {
  public:
    LoraSessionScope(const Executor& executor, const Session& session)
        : scope_(executor, session) {}

  private:
    LoraPassScope scope_;
  };
  /// Within an open pass: the current projection's row 0 is `rows` rows
  /// further into the pass (a chunk loop over the pass's rows).
  class LoraRowScope {
  public:
    LoraRowScope(const Executor& executor, std::uint32_t rows) noexcept
        : executor_(executor), saved_(executor.lora_pass_.row_offset) {
      executor_.lora_pass_.row_offset += rows;
    }
    ~LoraRowScope() { executor_.lora_pass_.row_offset = saved_; }
    LoraRowScope(const LoraRowScope&) = delete;
    LoraRowScope& operator=(const LoraRowScope&) = delete;

  private:
    const Executor& executor_;
    std::uint32_t saved_;
  };
  /// Counts a hooked projection call: only the outermost one hooks.
  struct LoraNest {
    const Executor& executor;
    bool outer;
    explicit LoraNest(const Executor& e) noexcept
        : executor(e), outer(e.lora_depth_++ == 0) {}
    ~LoraNest() { --executor.lora_depth_; }
    LoraNest(const LoraNest&) = delete;
    LoraNest& operator=(const LoraNest&) = delete;
  };
  /// The pass's adapted roles in `layer` (a model layer or the MTP block).
  [[nodiscard]] route::AdaptedRoles LoraRoles(
      const DeviceLayer& layer) const noexcept;
  /// route::LoraAllows for the pass's adapted roles in `layer`.
  [[nodiscard]] bool LoraAllows(route::LoraFusedRoute route,
                                const DeviceLayer& layer) const noexcept {
    return !lora_pass_.active || route::LoraAllows(route, LoraRoles(layer));
  }
  /// Whether the pass adapts any matrix that `w` computes.
  [[nodiscard]] bool LoraAdapts(const DeviceTensor& w) const noexcept;
  /// Adds the deltas of the adapted matrices `w` computes to its output
  /// rows: x [rows][w.cols] plain input, y the output columns [first_col,
  /// first_col + cols) of w ([rows][ldy]); cols 0 means all of w's rows.
  /// Only the matrices that lie wholly in that view. A no-op unless `nest`
  /// is the outermost hooked call.
  bool LoraAfter(const LoraNest& nest, const DeviceTensor& w, const float* x,
                 float* y, std::uint32_t rows, std::string* error,
                 std::uint32_t ldy = 0, std::uint32_t first_col = 0,
                 std::uint32_t cols = 0) const;
  /// The routed experts' deltas over `assignments` = tokens * used rows of
  /// y ([assignments][w.rows]) in token-major order: assignment r reads
  /// expert ids[r] and x row r / x_div ([.][w.cols]); x_div = used for the
  /// gate/up projections, 1 for the down projection.
  bool LoraAfterExperts(const DeviceTensor& w, const float* x, float* y,
                        std::uint32_t assignments, const std::int32_t* ids,
                        std::uint32_t x_div, std::uint32_t used,
                        std::string* error) const;
  /// The same with any input and destination rows (y's ldy and cols are
  /// w's) and row map: a list sorted by expert (LoraRows::list, source rows
  /// are assignments, `list_rows` entries at most) groups each expert's
  /// rows.
  bool LoraAfterExperts(const DeviceTensor& w, LoraInput x, LoraColumns y,
                        std::uint32_t assignments, LoraRows row_map,
                        std::uint32_t used, std::string* error,
                        std::uint32_t list_rows = 0) const;
  /// The pass's rows [row_offset, row_offset + rows / per_row) of adapted
  /// matrix `matrix`, each pass row covering `per_row` call rows:
  /// AfterMatrix per group of at most kMaxSpans sessions.
  /// With a row list (LoraRows::list), every group launches over its
  /// `list_rows` entries.
  bool PassLora(int matrix, LoraInput x, std::uint32_t ldx, std::uint32_t rows,
                std::uint32_t per_row, const LoraColumns& columns,
                LoraRows row_map, std::string* error,
                std::uint32_t list_rows = 0) const;
  /// Every profile direction, [rows][hidden], uploaded once at load.
  float* abliteration_directions_{nullptr};
  /// One writer's projection site: the session's device settings (null OFF).
  /// `{}` is OFF. No member initializers: a default argument below uses it
  /// inside this class.
  /// `adds`/`add_mask`: a combination's additive blocks (consecutive from
  /// `adds`) that add at this site after `settings` projects.
  struct AbliterationSite {
    const float* settings;
    std::uint32_t layer;
    bool mlp;
    const float* adds;
    std::uint32_t add_mask;
    [[nodiscard]] bool on() const noexcept {
      return settings != nullptr || add_mask != 0;
    }
  };
  /// A combination's additive blocks at site `site`: the first block and the
  /// mask of those adding there.
  std::pair<const float*, std::uint32_t> SiteAdds(const Session& session,
                                                  std::uint32_t site) const {
    if (!session.abliteration_ || session.abliteration_add_sites_.empty())
      return {nullptr, 0};
    return {session.abliteration_device_.get() +
                std::size_t{session.abliteration_add_first_} *
                    qwen::AbliterationWeightedWords(config().num_layers),
            session.abliteration_add_sites_[site]};
  }
  /// The block projecting at site `site` (AbliterationWeightIndex - 1).
  const float* SiteAbliteration(const Session& session,
                                std::uint32_t site) const {
    if (!session.abliteration_)
      return nullptr;
    if (session.abliteration_sites_.empty())
      return session.abliteration_device_.get();
    const auto block = session.abliteration_sites_[site];
    return block < 0
               ? nullptr
               : session.abliteration_device_.get() +
                     std::size_t(block) *
                         qwen::AbliterationWeightedWords(config().num_layers);
  }
  AbliterationSite AbliterationAt(const Session& session, std::uint32_t layer,
                                  bool mlp) const {
    const auto site = (mlp ? config().num_layers : 0) + layer;
    const auto [adds, mask] = SiteAdds(session, site);
    return {SiteAbliteration(session, site), layer, mlp, adds, mask};
  }
  void ProjectAbliteration(float* output, std::uint32_t rows,
                           AbliterationSite site) const;
  /// The session's device settings while ON with a nonzero residual strength
  /// (qwen::AbliterationSettings::ResidualActive), else null. Only such a
  /// session projects the post-layer residual, and it then takes the unfused
  /// layer end: the FFN combine computes no norm of the next mixer, so nothing
  /// derived from the residual predates the projection.
  const float* ResidualAbliteration(const Session& session) const {
    return session.abliteration_ && session.abliteration_->ResidualActive()
               ? session.abliteration_device_.get()
               : nullptr;
  }
  /// The block projecting the post-layer residual of `layer`: one profile's
  /// block at every layer while ResidualAbliteration; a combination's block
  /// only at layers with a residual strength.
  const float* ResidualAbliterationAt(const Session& session,
                                      std::uint32_t layer) const {
    return ResidualAbliteration(session)
               ? SiteAbliteration(session, 2 * config().num_layers + layer)
               : nullptr;
  }
  /// Union bases in the reserved rows after the profiles': first row, row
  /// count and references by key; `union_used_` marks occupied rows.
  struct UnionRows {
    std::uint32_t first;
    std::uint32_t count;
    std::uint32_t references;
  };
  /// Guards union_rows_ and union_used_: sessions take rows on the scheduler
  /// thread while request preparation checks them on HTTP threads.
  mutable std::mutex union_mutex_;
  mutable std::unordered_map<std::string, UnionRows> union_rows_;
  mutable std::vector<bool> union_used_;
  std::uint32_t union_first_{0};
  /// Projects (then adds to) `session`'s post-layer residual rows of
  /// `layer`, every HC stream: one session's whole residual site.
  void ProjectResidual(float* res, const Session& session, std::uint32_t layer,
                       std::uint32_t rows) const;
  /// A batched block output's abliteration (the attention/mixer output
  /// before the FFN combine, or the FFN output with `ffn`) and its additive
  /// sites, per session's rows.
  void AbliterateBatchOutput(std::span<const BatchItem> items,
                             std::span<const std::uint32_t> offsets,
                             float* output, std::uint32_t il, bool ffn,
                             std::uint32_t rows) const;
  /// A decode batch's additive profiles (R5) at `site` (writer or residual
  /// rows of `layer`), after its projection: one launch per additive slot
  /// any session uses. Returns which sessions added.
  std::array<bool, kBatchSessions> AddBatchSites(
      std::span<const BatchItem> items, std::span<const std::uint32_t> offsets,
      float* output, std::uint32_t layer, std::uint32_t site,
      std::uint32_t rows, bool residual) const;
  friend struct ExecutorTestAccess;
  // Session::ConfigureLora reads the adapters' device slots.
  friend class Session;

  enum class DiagnosticStage { kTarget, kDraft, kHead, kCatchUp };
  struct DiagnosticPhase {
    const Executor& executor;
    DiagnosticStage stage;
    std::chrono::steady_clock::time_point started{};
    DiagnosticPhase* parent{nullptr};
    double children_ms{0};
    bool active{false};
    DiagnosticPhase(const Executor& e, DiagnosticStage s);
    ~DiagnosticPhase();
  };
  mutable bool diagnostics_active_{false};
  mutable std::uint32_t diagnostic_depth_{0};
  mutable DiagnosticPhase* diagnostic_phase_{nullptr};
  mutable std::chrono::steady_clock::time_point diagnostic_started_{};
  mutable MtpCycleDiagnostics cycle_diagnostics_{};
  bool DiagnosticCount(const std::uint32_t* device, std::uint64_t* total,
                       std::string* error_msg) const;

  /// Visits every device region of a snapshot in payload order with
  /// (device pointer or null when sizing, payload offset, bytes, name).
  /// Returns the payload size, or 0 once a visit failed.
  template<typename Visit>
  static std::uint64_t WalkSnapshot(const SnapshotHeader& h,
                                    const Session* session, Visit&& visit);

  /// An activation batch quantized once for the decode GEMVs; `data` is
  /// null when the batch is wide enough for the tiled path.
  struct Q8Input {
    const float* x;
    const void* data;
    std::uint32_t n;
    std::uint32_t k;
  };
  /// `q8_weight`: the consumer is a plain Q8_0 GEMV (an EXL3 model's mixer
  /// copies), which needs the Q8_1 rows even where EXL3 reads FP32.
  bool Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                Q8Input* q, std::string* error_msg,
                bool q8_weight = false) const;
  /// Q8_1 rows of a small-batch input that its producer kernel already
  /// wrote (byte-identical to Quantize's), or null.
  const void* ReadyQ8(const float* x, std::uint32_t n_tokens,
                      std::uint32_t k) const;
  /// Forgets the producer-written Q8_1 rows (their sources are rewritten).
  void DropReadyQ8() const;
  bool Dense(const DeviceTensor& w, const Q8Input& q, float* out,
             std::string* error_msg) const;
  bool DenseImpl(const DeviceTensor& w, const Q8Input& q, float* out,
                 std::string* error_msg) const;
  /// The Q6_K output head (DeviceModel::output_q6k) through the native
  /// kernel, eight rows per launch at most, so a row's logits do not depend
  /// on the batch width.
  bool HeadQ6K(const float* x, float* out, std::uint32_t n_tokens,
               std::string* error_msg) const;
  /// Hooked (LoraAfter) when outermost; the *Impl bodies project only.
  bool Dense(const DeviceTensor& w, const float* x, float* out,
             std::uint32_t n_tokens, std::string* error_msg) const;
  bool DenseImpl(const DeviceTensor& w, const float* x, float* out,
                 std::uint32_t n_tokens, std::string* error_msg) const;
  /// Whether DenseSharedSlices covers Dense(a) and Dense(b) here: two
  /// decode/verify views of one EXL3 tensor (the indexer's index_qk_proj).
  bool SharedSlices(const DeviceTensor& a, const DeviceTensor& b) const;
  /// Dense(a, x, out_a) then Dense(b, x, out_b) with one projection pass of
  /// their shared tensor and the same values (Exl3ProjectionSlices).
  bool DenseSharedSlices(const DeviceTensor& a, float* out_a,
                         const DeviceTensor& b, float* out_b, const float* x,
                         std::uint32_t n_tokens, std::string* error_msg) const;
  bool DenseSharedSlicesImpl(const DeviceTensor& a, float* out_a,
                             const DeviceTensor& b, float* out_b,
                             const float* x, std::uint32_t n_tokens,
                             std::string* error_msg) const;
  /// Cache-only MTP uses the packed GGUF slice or the separate EXL3 K/V
  /// group. Separate outputs retain the full attention path's arithmetic.
  bool MtpKvProjection(const DeviceLayer& layer, const float* x,
                       std::uint32_t rows, std::string* error_msg) const;
  bool StoreMtpKv(const DeviceLayer& layer, const Session& session,
                  std::uint32_t rows, const YarnRope& yarn,
                  std::string* error_msg) const;
  /// A cache-only MTP pass's indexer keys: stores the `rows` raw keys `ik`
  /// at the draft position `pos` and pools the `pool` blocks they complete.
  void StoreMtpIndexerRows(const DeviceLayer& layer, Session& session,
                           const float* ik, std::uint32_t rows,
                           std::uint32_t pos, std::uint32_t pool) const;
  /// out = (up . x) * silu(gate . x); s_.shexp_gate is scratch.
  /// With `down` (the projection that consumes the result), a wide batch
  /// leaves only that projection's staged input form (F16 rows in
  /// s_.x_half or the tiled Q8 layout in s_.x_q8t, registered in the input
  /// cache); `out` then holds the gate projection, not the result.
  /// `fused` false (route::LoraFusedRoute::kSharedGatedQ8) keeps the gated
  /// Q8_0 GEMV off: gate and up materialise for their LoRA hooks.
  bool GatedDense(const DeviceTensor& up, const DeviceTensor& gate,
                  const float* x, float* out, std::uint32_t n_tokens,
                  const DeviceTensor* down, std::string* error_msg,
                  bool fused = true) const;
  /// Reuse or populate the F16 activation staging buffer.
  void PrepareHalfInput(const float* x, std::uint32_t rows,
                        std::uint32_t cols) const;
  /// Whether a wide dense Q8_0 projection takes the F16 WMMA GEMM.
  bool DenseF16Route(const DeviceTensor& w, std::uint32_t n_tokens) const;
  /// Whether both stacked SSM projections of a linear layer read only the
  /// wide mixer's F16 input, so the mixer writes no F32/Q8 copies of mixed.
  bool HalfOnlyMixer(const DeviceLayer& l, std::uint32_t n_tokens) const;
  /// A layer's projections of `mixed` the HC mixer's EXL3 decode epilogue
  /// rotates: Q, K and V, or the split q|k|v and gate (none when the SSM
  /// input is stacked).
  struct MixerRotate {
    std::array<const DeviceTensor*, 3> tensors{};
    std::size_t count{0};
    [[nodiscard]] std::span<const DeviceTensor* const> span() const {
      return {tensors.data(), count};
    }
  };
  static MixerRotate MixerRotateOf(const DeviceLayer& l);
  /// The next mixer's norm the FFN combine of layer `il` forms: none after
  /// the last layer, before a PLE layer, or when the session projects its
  /// post-layer residual (`residual_projected`).
  const float* NextMixerNorm(std::uint32_t il, bool residual_projected) const;
  void RoutedHints(const DeviceTensor& w, std::uint32_t n_tokens) const;
  /// Reads the routing of the current batch back and derives the tile
  /// hints for its expert GEMMs (tiled batches only).
  /// `wide`: prefill passes may take the 128-row map (the paired gate/up
  /// tiles); false keeps the narrow map every split route reads.
  bool RouteHints(std::uint32_t n_tokens, std::string* error_msg,
                  bool wide = true) const;
  /// Routed gate/up projections followed by SwiGLU.
  /// `fused` false (route::LoraFusedRoute::kRoutedFused): gate and up
  /// through Experts each, with their LoRA hooks, then Swiglu.
  bool GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                    const float* x, const std::int32_t* ids, float* out,
                    std::uint32_t n_tokens, std::uint32_t n_used,
                    std::string* error_msg, bool fused = true) const;
  bool Experts(const DeviceTensor& w, const float* x, const std::int32_t* ids,
               float* out, std::uint32_t n_rows, std::uint32_t n_used,
               std::uint32_t n_tokens, std::string* error_msg) const;
  /// `normed` says the previous Combine already produced m's grouped norm
  /// of res (F32 in s_.xn, or F16 plus tiled Q8 on the wide route).
  /// `half_only` leaves only the F16 copy of `mixed`; `no_f32` keeps its
  /// F16 and tiled Q8 copies but skips the F32 rows nothing reads.
  /// `rotate_for`: the EXL3 decode projections (one group, or gate/up of
  /// the shared MLP) that read `mixed` next; the epilogue also writes their
  /// rotated input where Exl3Slabs applies.
  bool HcMix(const DeviceMixer& m, const float* res, bool normed, float* mixed,
             float* inject, std::uint32_t n_tokens, std::string* error_msg,
             bool half_only = false, bool no_f32 = false,
             std::span<const DeviceTensor* const> rotate_for = {}) const;
  /// Share mixer projections across decode requests without selecting the
  /// prefill arithmetic. Injection rows are compact across the whole batch.
  bool HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                  float* mixed, float* inject, std::uint32_t rows,
                  std::string* error) const;
  void CombineBatch(float* res, const float* gamma, std::uint32_t rows) const;
  /// Residual update by the block output plus the grouped norm for the next
  /// mixer (`gamma`); wide batches write it as F16 and tiled Q8. With that
  /// mixer's F32 `inject_w`, the fused MoE combine also leaves its inject
  /// partials in s_.inject (handoff_.inject_fused).
  /// defer_res: the caller's next mixer and combine read res (EXL3
  /// prefill attention combine); a four-lane combine with a deferred norm
  /// may then leave its update to them (handoff_.exl3_res_pending).
  /// `next`: a GGUF decode combine whose next mixer HcMix runs immediately
  /// after, with nothing reading res, xn or block_out in between, is left
  /// to that mixer's single HcMixQ8Fused launch (FusedMixer; see
  /// handoff_.pending_combine).
  void Combine(float* res, const float* gamma, std::uint32_t n_tokens,
               const float* inject_w = nullptr, bool defer_res = false,
               AbliterationSite ablation = {},
               const DeviceMixer* next = nullptr) const;
  /// Whether HcMix runs a decode batch of `m` as one HcMixQ8Fused launch:
  /// GGUF Q8_0 mixers of the model's geometry, 1 to 8 decode rows. EXL3
  /// keeps its separate kernels (its epilogue rotates the EXL3 input slabs).
  bool FusedMixer(const DeviceMixer& m, std::uint32_t n_tokens) const;
  /// Launches the combine (and MoE epilogue) a Combine left to a fused
  /// mixer that did not follow; nothing when none is pending.
  void FlushPendingCombine() const;
  /// Forgets, without running it, any fused-mixer combine, deferred decode
  /// MoE epilogue or deferral permission an earlier (cancelled or failed)
  /// pass left: its operands belong to that pass, never to the next one.
  void DropPendingDispatch() const {
    handoff_.pending_combine = {};
    handoff_.moe_vec_pending = false;
    handoff_.moe_defer_ok = false;
  }
  /// Moe's deferred decode epilogue into s_.block_out
  /// (handoff_.moe_vec_pending).
  void PendingMoeEpilogue(std::uint32_t n_tokens) const;
  struct PendingCombine;
  /// HcMix of `m` as one HcMixQ8Fused launch that also runs the pending
  /// combine `p` (and its MoE epilogue). `handled` is false, with nothing
  /// launched, when the launch rejects the operands; otherwise returns
  /// whether the rest of the mixer (a quantized inject projection) ran.
  bool FusedHcMix(const DeviceMixer& m, const PendingCombine& p, float* mixed,
                  float* inject, std::uint32_t n_tokens, std::string* error_msg,
                  bool* handled) const;
  /// An EXL3 prefill combine's residual update left out of `res` for the
  /// FFN mixer's recomputed norm and the next combine.
  struct PendingResidual {
    float* res{nullptr};
    DeferredResidual update;
    std::uint32_t rows{0};
  };
  /// Writes a pending deferred update into its residual (HcApplyDeferred,
  /// the same FMA), for a reader that cannot add it itself.
  void ApplyPendingResidual() const;
  /// Hashes the batch's n-gram rows and starts reading them from disk, so
  /// the read overlaps the layers before the PLE one.
  bool PleFetch(Session& s, std::span<const std::int32_t> tokens,
                bool speculative, std::string* error_msg) const;
  bool WaitPle(std::string* error_msg) const;
  /// Starts reading `next`'s rows into the prefetch buffer. Best effort: a
  /// prefetch that cannot start is skipped.
  void PrefetchPle(const Session& s, std::span<const std::int32_t> next) const;
  /// Waits for a prefetch in flight before another read; its rows stay
  /// claimable.
  void FinishPrefetch() const;
  bool Ple(const DeviceLayer& l, Session& s, std::uint32_t n_tokens, float* res,
           bool speculative, std::string* error_msg,
           bool embeddings_ready = false,
           PrefillCheckpoint* checkpoint = nullptr) const;
  bool LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                       const float* x, float* out, std::uint32_t n_tokens,
                       bool speculative, std::string* error_msg,
                       bool projections_ready = false,
                       bool project_output = true,
                       GdnCheckpoint checkpoint = {}) const;
  /// `pos`/`first_block` are device values; `start_pos` and `pool_grid`
  /// are their host-side counterparts for the eager-only decisions.
  bool Attention(const DeviceLayer& l, Session::AttentionState& s,
                 const float* x, float* out, std::uint32_t n_tokens,
                 const std::uint32_t* pos, const std::uint32_t* first_block,
                 std::uint32_t start_pos, std::uint32_t pool_grid,
                 std::uint32_t max_context, bool sparse, std::string* error_msg,
                 bool last_only = false, bool projections_ready = false,
                 bool project_output = true,
                 std::uint32_t checkpoint_tokens = 0) const;
  /// The attention, KVarN chunk bookkeeping and output projection of a
  /// KVarN layer after its rows are written (Attention).
  bool KvarnAttention(const DeviceLayer& l, const Session::AttentionState& s,
                      std::uint32_t n_tokens, const std::uint32_t* pos,
                      std::uint32_t start_pos, const std::uint32_t* mask,
                      bool last_only, bool project_output, float* out,
                      std::string* error_msg) const;
  /// Whether side_stream_ is part of a graph capture (no synchronize).
  [[nodiscard]] bool SideCapturing() const;
  /// Decode weight prefetch (upstream #1433): inside a Run pass of at most
  /// kVecBatch decode rows, queues reads of the first `a_bytes`/`b_bytes` of
  /// each weight on weight_prefetch_stream_ once the main stream reaches
  /// this point, so that the later projection reads them from the MALL.
  /// Exact: only the cache state changes.
  void PrefetchWeights(std::uint32_t n_tokens, const DeviceTensor* a,
                       std::size_t a_bytes, const DeviceTensor* b = nullptr,
                       std::size_t b_bytes = 0) const;
  /// Orders the main stream after the queued prefetches (end of every Run
  /// pass, so of every capture).
  void JoinWeightPrefetch() const;
  /// Zeroes the fused decode launches' counters (RouterFused, the fused GDN,
  /// HcMixQ8Fused) on stream_ after a pass failed part-way, so a launch that
  /// never ran to completion cannot leave them set for the next pass. Not while
  /// capturing.
  void ResetFusedCounters() const;
  /// The down weights a decode pass of mixer `m` reads (HcMix): the Q8_0
  /// copy on EXL3 models that keep one, else `down`.
  [[nodiscard]] const DeviceTensor& DecodeMixerDown(
      const DeviceMixer& m) const noexcept {
    return format_.decode_mixer_copies && !m.down_q8.empty() ? m.down_q8
                                                             : m.down;
  }
  /// Orders the main stream after the work queued on side_stream_.
  bool JoinSide(std::string* error_msg) const;
  /// Decode/verify: queues `enqueue`'s launches on side_stream_ after the
  /// work queued so far, with Dense's EXL3 projections on exl3_side_; the
  /// main stream joins them at JoinSide. False when the side branch is
  /// unavailable (nothing queued) or a launch failed.
  bool ForkSide(const std::function<bool()>& enqueue,
                std::string* error_msg) const;
  [[nodiscard]] bool SideBranchAvailable() const noexcept;
  bool Moe(const DeviceLayer& l, const float* x, float* out,
           std::uint32_t n_tokens, std::string* error_msg,
           bool last_only = false) const;
  /// Whether MoeExperts takes the routed F16 WMMA route, whose epilogue the
  /// following combine absorbs (see Moe).
  bool WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const;
  /// The WMMA routed experts of an adapted pass (after RoutedCompact and
  /// the narrow map): gate and up apart, each with its LoRA delta over the
  /// expert-sorted rows, SwiGLU, the down GEMM and its delta on the F16
  /// down rows. Leaves s_.down_e as the paired route does.
  bool WmmaAdaptedExperts(const DeviceLayer& l, const __half* x_half,
                          WeightType gate_type, std::uint32_t n_tokens,
                          std::string* error) const;
  /// Runs routed experts after the router and shared expert are ready.
  bool MoeExperts(const DeviceLayer& l, const float* x, float* out,
                  std::uint32_t n_tokens, std::string* error_msg) const;
  bool MoeBatch(const DeviceLayer& l, const float* x, float* out,
                std::uint32_t rows, std::string* error) const;
  /// Whether a draft of `session` requesting the small head gets it.
  bool UseDraftSubset(const Session& session, bool requested) const noexcept {
    return requested && !model_->draft_output().empty() &&
           session.mtp_.draft_rows != nullptr;
  }
  /// The session's draft table as a weight of kMtpDraftExtraRows rows.
  DeviceTensor DraftTable(const Session& session) const noexcept;
  /// Small-head draft logits: prefix rows, then the table rows with empty
  /// slots at -infinity. With a 4-bit prefix copy (has_draft_copy()), a
  /// Q8_0 head's drafts always score the prefix from it; an EXL3 head's
  /// only with `q4k_prefix` (sampled drafts) or `sketch`, otherwise from
  /// the EXL3 head. `sketch` (a greedy draft under MtpConfidenceRule) reads
  /// the copy's two-bit sketch: the prefix rows near its argmax get the
  /// copy's exact logits, the other prefix rows -infinity.
  /// Each row then takes the session's LoRA head delta (DraftHeadLora).
  bool DraftLogits(const Session& session, const float* x, float* logits,
                   std::string* error_msg, bool q4k_prefix,
                   bool sketch = false) const;
  /// DraftLogits without the LoRA delta.
  bool DraftLogitsBase(const Session& session, const float* x, float* logits,
                       std::string* error_msg, bool q4k_prefix,
                       bool sketch = false) const;
  /// Logits of the Q4_K draft head prefix copy (DeviceModel::draft_output())
  /// for `rows` (1..Scratch::kDraftHeadRows) rows `x`, [rows][prefix]. Each
  /// row's logits are the same at any `rows`.
  bool DraftPrefixQ4K(const float* x, float* logits, std::string* error_msg,
                      std::uint32_t rows = 1) const;
  /// Selects the greedy token or compact candidates from MTP draft logits.
  /// With `draft`, the logits come from that session's small head and the
  /// returned IDs are remapped to token IDs. `sketch`: see DraftLogits.
  /// `session`'s LoRA adapters add their head delta.
  bool MtpHead(const Session& session, const DeviceMixer& head,
               const float* res, bool token, bool candidates,
               const Session* draft, std::string* error_msg,
               bool sketch = false) const;
  /// Enqueues one trunk batch (control and token upload through logits).
  bool ForwardBody(Session& session, std::uint32_t n, std::uint32_t n_logits,
                   bool download_logits, bool speculative, bool sparse,
                   std::uint32_t start_pos, std::uint32_t pool_grid,
                   std::uint32_t first_layer, std::uint32_t end_layer,
                   std::string* error_msg,
                   PrefillCheckpoint* checkpoint = nullptr,
                   bool embeddings_ready = false) const;
  bool MtpBody(Session& session, std::uint32_t n, std::uint32_t pos, bool token,
               bool candidates, std::string* error_msg, std::uint32_t pool_grid,
               const float* hidden_source, MtpTrace* trace, bool kv_only,
               bool draft_subset, bool sketch = false) const;
  /// Runs `body` eagerly, or as the session's captured graph for `key`
  /// when `graph` is set. A prefix may leave its work queued so the host
  /// can wait for disk reads while the GPU computes it.
  bool Run(Session& session, std::uint64_t key, bool graph,
           const std::function<bool()>& body, std::string* error_msg,
           bool synchronize = true) const;
  /// The host-side dispatch state a pass advances. A pass that is executed
  /// and then recorded again must restore it first (Run), as must a pass
  /// that only measures (CalibrateDecodeOverlap).
  [[nodiscard]] auto DispatchState() const {
    return std::tie(staging_, handoff_, q8_slot_);
  }
  /// A copy of the DispatchState values, to assign back to it.
  [[nodiscard]] auto SavedDispatch() const {
    return std::apply(
        [](const auto&... fields) { return std::make_tuple(fields...); },
        DispatchState());
  }
  /// Times every layer's one-row MoE with and without the Q8_0 shared-expert
  /// overlap and keeps the faster layout in decode_overlap_ (upstream
  /// #1107). Create calls it once, after carving scratch. Touches only
  /// scratch and restores DispatchState: no session or model state.
  bool CalibrateDecodeOverlap(std::string* error_msg);

  /// The executor's choices that follow the model's weight format, decided
  /// once in Create (For). EXL3 models keep the arithmetic their port
  /// established; GGUF models take the upstream-matched one-launch routes.
  /// Call sites test the named choice, never the format.
  struct FormatPolicy {
    /// The model stores EXL3 weights: the EXL3-only facilities (the head's
    /// draft prefix choice, grouped MTP Q/K/V, cycle diagnostics).
    bool exl3_weights{false};
    /// Plain weights other than Q8_0 project FP32 rows through the stable
    /// small GEMM (Exl3Projection, Quantize skips their Q8_1 rows).
    bool stable_projections{false};
    /// The one-launch GGUF decode kernels: fused HC mixer, alpha/beta in
    /// GatedDeltaNet, fused router, fused indexer.
    bool fused_decode_kernels{true};
    /// One HC combine kernel per phase at every width: prefill chunks take
    /// the four-lane combine (with the F16 norm copy and the deferred
    /// residual write) and the F16 gate and mixed copies and fused query
    /// rows; decode and verify passes keep the per-stream combine.
    bool fixed_width_prefill{false};
    /// Decode/verify attention prepares Q, K and V in one PrepareAttention.
    bool decode_prepare_attention{false};
    /// Attention reads the first indexer_top_k positions as a dense prefix.
    bool dense_attention_prefix{false};
    /// Non-prefill HC mixers, single-request and batched, read the Q8_0
    /// down copy (or the deep F16 down kernel) instead of the stored down
    /// projection.
    bool decode_mixer_copies{false};
    /// Batched combines and mixers write Q8_1 rows of xn and mixed for the
    /// Q8_0 projections that read them.
    bool batch_q8_rows{true};
    /// GatedDeltaNet's causal convolution uses its stable sum order.
    bool stable_conv{false};
    static FormatPolicy For(const DeviceModel& model) {
      const bool exl3 = model.output().exl3 != nullptr;
      return {.exl3_weights = exl3,
              .stable_projections = exl3,
              .fused_decode_kernels = !exl3,
              .fixed_width_prefill = exl3,
              .decode_prepare_attention = exl3,
              .dense_attention_prefix = exl3,
              .decode_mixer_copies = exl3,
              .batch_q8_rows = !exl3,
              .stable_conv = exl3};
    }
  };

  const DeviceModel* model_{nullptr};
  route::RoutePolicy routes_;
  FormatPolicy format_;
  NgramTable* ngram_{nullptr};
  Options options_;
  [[nodiscard]] std::shared_ptr<SnapshotAllocator> GetSnapshotAllocator() const;
  mutable std::once_flag snapshot_allocator_once_;
  mutable std::shared_ptr<SnapshotAllocator> snapshot_allocator_;
  mutable std::shared_ptr<void> checkpoint_storage_;
  /// The stream kernels are queued on. Overlapped work swaps in side_stream_
  /// for its launches and joins back through side_done_ (JoinSide).
  mutable hipStream_t stream_{nullptr};
  hipStream_t side_stream_{nullptr};
  hipEvent_t side_start_{nullptr};
  hipEvent_t side_done_{nullptr};
  mutable bool side_pending_{false};  ///< side_done_ not yet waited on
  /// MaterializeGdn(kIdle)'s stream (never the executor stream, which a
  /// peer may be recording a graph on).
  hipStream_t chain_stream_{nullptr};
  /// Decode passes chain their recurrent state (GdnChainWords). Always on;
  /// GPU tests turn it off for reference runs (ExecutorTestAccess).
  bool gdn_chain_enabled_{true};
  /// The chain words of the chained Forward in progress, or null:
  /// LinearAttention chains only while it is set.
  mutable const GdnChainWords* gdn_chain_{nullptr};
  /// Set by ForwardWide around an inner segment's LinearAttention: the
  /// speculative pass also stores its end state (GdnChain::store).
  mutable bool gdn_store_records_{false};
  /// With gdn_store_records_: where that segment stores its end state
  /// instead of in place (GdnChain::store_to), or null.
  mutable void* gdn_store_to_{nullptr};
  /// Set once ForwardWide launches its first GDN segment (its failure then
  /// marks the session's recurrent state inconsistent).
  mutable bool wide_gdn_written_{false};
  /// Puts `session` back to its state before a failed or cancelled
  /// ForwardWide (see Session::WidePassUndone). False when a device copy
  /// fails; the caller then marks the recurrent state inconsistent.
  bool UndoWidePass(Session& session, const NgramHistory& ngram,
                    std::string* error_msg) const;
  /// Whether 1-8-row decode passes run the Q8_0 shared expert on
  /// side_stream_ (upstream #1048/#1107). Their graphs then fork and join
  /// once per MoE layer; what those dependencies cost depends on the
  /// runtime (cheap on Linux/ROCm 10.1, about 50 us per layer on
  /// Windows/TheRock 10.0), so Create measures both layouts
  /// (CalibrateDecodeOverlap). Wide and prefill passes always overlap; EXL3
  /// decode keeps its own fused shared MLP overlap.
  bool decode_overlap_{false};
  /// CalibrateDecodeOverlap's fastest serial and overlapped passes.
  double overlap_serial_ms_{0};
  double overlap_overlapped_ms_{0};
  /// Decode weight prefetch (PrefetchWeights): a read-only stream that warms
  /// the last-level cache with weights a later kernel of the pass reads,
  /// while short latency-bound kernels leave DRAM idle.
  hipStream_t weight_prefetch_stream_{nullptr};
  hipEvent_t weight_prefetch_fork_{nullptr};
  hipEvent_t weight_prefetch_done_{nullptr};
  mutable bool weight_prefetch_pending_{false};
  /// Set while Run executes or records a pass: only there is every queued
  /// prefetch joined before the pass ends.
  mutable bool weight_prefetch_scope_{false};
  /// Set with decode_overlap_ in Create: both depend on cheap cross-stream
  /// dependencies inside decode graphs. EXL3 models have no Q8_0 shared
  /// expert to measure, so they keep it off until a GPU A/B qualifies it.
  bool decode_prefetch_{false};
  /// Zeroed counters of the block-range fused decode launches (upstream
  /// #1459), each back at zero when its launch ends. One per executor: the
  /// launches run in stream order on stream_.
  void* router_fused_state_{nullptr};   ///< RouterFused
  void* gdn_fused_state_{nullptr};      ///< GatedDeltaNet's fused decode
  void* indexer_fused_state_{nullptr};  ///< IndexerDecodeFused
  /// IndexerDecodeFused's projection-free launch on side_stream_ (the EXL3
  /// decode indexer branch), which may run beside a main-stream launch.
  void* indexer_side_fused_state_{nullptr};
  void* hc_fused_state_{nullptr};  ///< HcMixQ8Fused (upstream #894)
  hipEvent_t counts_ready_{nullptr};
  hipblasHandle_t blas_{nullptr};
  std::unique_ptr<BlasLt> blaslt_;

  // Scratch, sized for max_batch tokens. Names follow reference.cpp.
  struct Scratch {
    std::int32_t* tokens;
    void* x_half;   ///< activations narrowed to the weight's 16-bit type
    void* x_q8[2];  ///< Q8_1 activations of a decode batch, alternating
    /// Q8_1 rows of a decode batch written by the kernel that produces
    /// them: xn by HcCombine, lo by SiluScale, mixed by the mix epilogue.
    void* xn_q8_1;
    void* lo_q8_1;
    void* mixed_q8_1;
    void* gdn_q8_1;  ///< by the GDN epilogue (ssm_out's input)
    void* ctx_q8_1;  ///< by the attention output gate (attn_out's input)
    void* x_q8t;     ///< tiled Q8 activations of a wide batch (W8A8 route)
    float* res;
    float* xn;
    __half* xn_half;  ///< xn as F16 on the F16 mixer input route
    void* xn_q8t;     ///< xn as tiled Q8 for the W8A8 mixer down projection
    float* lo;
    float* hc_gate;
    float* mixed;
    float* inject;
    float* block_out;
    float* hc_defer_w;  ///< [t][4] stream weights of a deferred combine
    /// [t][4] stream norm scales of a combine that left s_.xn unwritten.
    float* xn_scale{nullptr};
    // linear attention
    float* qkv;
    float* z;
    float* qkvz;  ///< [t][qkv | z] from the stacked projection
    float* alpha_beta;
    float* conv_scratch;
    float* qn;
    float* kn;
    float* gdn_raw;
    float* gdn_out;
    // attention
    float* qg;  ///< [t][q|gate (; k ; v)]
    float* q;
    float* attn_gate;
    float* k;
    float* v;
    float* iq;
    float* ik;
    std::uint32_t* mask;
    float* scores;
    float* ctx;
    float* attn_partials;        ///< split-key partials of a narrow batch
    std::uint32_t* attn_lists;   ///< [row][selection budget] compacted blocks
    std::uint32_t* attn_counts;  ///< selected blocks per narrow-batch row
    // ple
    float* ple_emb;
    float* ple_key;
    float* ple_value;
    float* ple_query;
    float* ple_gated;
    float* ple_norm;
    float* ple_conv;
    float* ple_history_scratch;
    // moe
    float* router;
    std::int32_t* ids;
    std::uint32_t* expert_counts;
    // Routed WMMA route: 16-row padded bucket bounds, scatter cursors, the
    // compact row -> (token, slot) maps and the tiled Q8 gathered rows.
    std::int32_t* routed_bounds;
    std::int32_t* routed_cursors;
    std::int32_t* rows_token;
    std::int32_t* rows_slot;
    std::int32_t* routed_tiles;  ///< (expert | tile << 16) per launched tile
    float* weights;
    float* gate_e;
    float* up_e;
    float* down_e;
    float* shexp_gate;
    float* shexp_up;
    float* shexp_out;
    /// Shared-expert SwiGLU rows narrowed for the F16 down projection, so
    /// s_.x_half keeps the routed experts' token rows.
    __half* shexp_half;
    // head and hidden rows kept for the draft block
    float* logits;
    // mtp
    float* mtp_h;
    float* mtp_embd;
    float* mtp_eproj;
    float* mtp_res;
    ArgmaxCandidate* mtp_argmax;
    std::int32_t* mtp_token;
    /// Expert IDs (all zero) of the Q4_K draft head prefix's rows, one per
    /// batched draft row.
    static constexpr std::uint32_t kDraftHeadRows = 8;
    std::int32_t* draft_head_ids;
    /// The draft head sketch's two counters (qfn_mmq_q4_K_sketch_vec):
    /// zero between launches.
    std::uint32_t* draft_sketch_counters;
    std::uint32_t* mtp_ids;
    std::uint32_t* mtp_scratch_ids;
    float* mtp_scores;
  };
  mutable Scratch s_{};
  std::size_t half_input_cols_{0};
  Exl3Scratch exl3_{};
  /// A decode side branch's EXL3 projection scratch (ForkSide): its own
  /// rotated-input slab, segment counters and slice rows, so it may run
  /// beside a main-stream EXL3 GEMV.
  Exl3Scratch exl3_side_{};
  /// The scratch Dense's EXL3 projections use (exl3_ unless ForkSide).
  mutable const Exl3Scratch* dense_exl3_{nullptr};
  mutable std::uint64_t side_branches_{0};  ///< ForkSide calls (tests)
  mutable std::atomic<std::uint64_t> mixed_kv_only_cohorts_{0};  ///< tests
  gufo::hip::Exl3RotateProblem* exl3_dense_rotations_{nullptr};
  gufo::hip::Exl3GemmProblem* exl3_dense_gemms_{nullptr};
  struct Exl3DenseWorkspace {
    std::uint16_t* input{nullptr};
    std::size_t elements{0};
    gufo::hip::Exl3RotateProblem* rotations{nullptr};
    gufo::hip::Exl3GemmProblem* gemms{nullptr};
  };
  Exl3DenseWorkspace exl3_shared_workspace_{};
  bool Exl3DensePrefill(std::initializer_list<const DeviceTensor*> weights,
                        std::initializer_list<float*> outputs, const float* x,
                        std::uint32_t rows, std::string* error,
                        const Exl3DenseWorkspace* workspace = nullptr,
                        hipStream_t launch_stream = nullptr) const;
  bool Exl3DensePrefillImpl(std::initializer_list<const DeviceTensor*> weights,
                            std::initializer_list<float*> outputs,
                            const float* x, std::uint32_t rows,
                            std::string* error,
                            const Exl3DenseWorkspace* workspace,
                            hipStream_t launch_stream) const;
  /// Rows of `x` a producer epilogue (the GDN output norm) already rotated
  /// into Exl3DenseRotationSlab() for the prefill projection `linear`;
  /// forgotten by the next Exl3DensePrefill, which skips that rotation.
  struct Exl3PrefillRotated {
    const float* x{nullptr};
    std::uint32_t rows{0};
    const quant::exl3::DeviceLinear* linear{nullptr};
  };
  /// The trellis X3 route of Exl3DensePrefill (rotated input, fused GEMM).
  /// `pre`: the producer's rotation, used when it covers this whole call.
  bool Exl3DensePrefillFused(std::span<const DeviceTensor* const> weights,
                             std::span<float* const> outputs, const float* x,
                             std::uint32_t rows, std::string* error,
                             const Exl3DenseWorkspace* workspace,
                             hipStream_t launch_stream,
                             Exl3PrefillRotated pre) const;
  Exl3PrefillScratch exl3_prefill_{};
  std::size_t exl3_prefill_scratch_bytes_{0};
  [[nodiscard]] Exl3PrefillScratch Exl3PrefillView() const;
  bool Exl3Group(std::initializer_list<const DeviceTensor*> weights,
                 std::initializer_list<float*> outputs, const float* x,
                 std::uint32_t rows, std::string* error,
                 std::size_t shape_basis_n = 0) const;
  bool Exl3GroupImpl(std::initializer_list<const DeviceTensor*> weights,
                     std::initializer_list<float*> outputs, const float* x,
                     std::uint32_t rows, std::string* error,
                     std::size_t shape_basis_n) const;
  /// Whether Exl3Group projects `weights` as one fast group (equal rate and
  /// codebook) outside prefill; otherwise it projects each weight alone.
  [[nodiscard]] bool Exl3FastGroup(
      std::initializer_list<const DeviceTensor*> weights) const;
  bool PlainDensePrefill(const DeviceTensor& weight, const float* x, float* out,
                         std::uint32_t rows, std::string* error) const;
  bool Exl3Experts(const DeviceLayer& layer, const float* x, float* out,
                   std::uint32_t rows, std::string* error) const;
  /// Exl3Experts for a pass that adapts a routed expert projection of the
  /// layer (route::LoraFusedRoute::kExl3Routed): the routed GEMV route over
  /// 64-row chunks in every phase, with the gate/up and down LoRA deltas
  /// added to the raw dots between its stages (Exl3RoutedHooks; their B
  /// folded into the output basis at upload), then Exl3RoutedCombine.
  bool Exl3AdaptedExperts(const DeviceLayer& layer, const float* x, float* out,
                          std::uint32_t rows, std::string* error) const;
  [[nodiscard]] Scratch RowScratch(const Scratch& base,
                                   std::uint32_t offset) const;
  void UseScratch(const Scratch& scratch) const;
  /// Row buffers outside Scratch: one set per pass width.
  struct RowExtras {
    float* exl3_rotated{nullptr};
    std::size_t exl3_rotated_elements{0};
    float* exl3_slice{nullptr};
    std::size_t exl3_slice_elements{0};
    std::uint16_t* shared_input{nullptr};
    std::size_t shared_elements{0};
    Exl3PrefillScratch prefill{};
    __half* kvarn_k{nullptr};
    __half* kvarn_v{nullptr};
  };
  /// Carves every buffer with a row per pass token for `rows` rows with
  /// `allocate` (null on failure) into the row fields of `scratch` and into
  /// `extras`; other fields stay as they are. False when an allocation
  /// failed.
  [[nodiscard]] bool CarveRows(
      Scratch& scratch, RowExtras& extras, std::uint32_t rows,
      const std::function<void*(std::size_t)>& allocate,
      std::string* error_msg) const;
  /// Makes `scratch`, `extras` (sized for `rows`) the active set.
  void UseRows(const Scratch& scratch, const RowExtras& extras,
               std::uint32_t rows) const;
  /// The narrow set (max_batch rows, allocated) and the wide set
  /// (wide_pass_rows_, carved in scratch_arena_ and mapped only while
  /// AcquireWidePasses() holds it). Non-row Scratch fields are shared.
  Scratch narrow_s_{};
  RowExtras narrow_extras_{};
  Scratch wide_s_{};
  RowExtras wide_extras_{};
  std::unique_ptr<hip::ScratchArena> scratch_arena_;
  std::uint32_t wide_pass_rows_{0};
  std::string wide_unavailable_;
  /// The widest pass: what pinned host staging, n-gram gathers, detector
  /// rows and the sessions' raw indexer rings hold.
  std::uint32_t max_pass_rows_{1};
  /// Rows of the active set: wide_pass_rows_ during a wide pass.
  mutable std::uint32_t scratch_rows_{1};
  /// Set while a pass wider than max_batch is in flight.
  mutable bool wide_pass_running_{false};
  bool DenseBatch(const DeviceTensor& w, const float* x, float* out,
                  std::uint32_t rows, std::string* error_msg) const;
  bool DenseBatchImpl(const DeviceTensor& w, const float* x, float* out,
                      std::uint32_t rows, std::string* error_msg) const;
  /// An attention layer's batched projections of `x`: stacked Q/gate/K/V
  /// into `qg`, an EXL3 Q/K/V group, or separate Q/gate, K and V.
  bool AttentionProjectionsBatch(const DeviceLayer& l, const float* x,
                                 float* qg, float* k, float* v,
                                 std::uint32_t rows, std::string* error) const;
  bool GatedDenseBatch(const DeviceTensor& up, const DeviceTensor& gate,
                       const float* x, float* out, std::uint32_t rows,
                       std::string* error, bool fused = true) const;
  bool QuantizeBatch(const float* x, std::uint32_t rows, std::uint32_t cols,
                     std::string* error) const;
  bool AllocateBatch(std::string* error_msg) const;
  /// Shared transient storage, grown only for penalty-aware verification.
  mutable sampling::TokenPenalty* verification_penalties_{nullptr};
  mutable std::size_t verification_penalty_capacity_{0};
  static constexpr std::size_t kCompactPenaltyLimit = 4096;
  std::uint32_t* verification_ids_{nullptr};
  std::uint32_t* verification_scratch_ids_{nullptr};
  sampling::LogitCandidate* verification_candidates_{nullptr};
  sampling::LogitCandidate* verification_candidates_host_{nullptr};
  mutable std::vector<sampling::TokenPenalty> verification_penalty_host_;
  /// The request's Han set on the device, uploaded once per model set.
  mutable gufo::hip::DeviceTokenSet han_tokens_;
  /// The request's logit-bias rows on the device, uploaded per combination.
  mutable gufo::hip::DeviceLogitBias logit_bias_;
  /// Sets the Han set of `rows` when the sampler's scale is active, and
  /// each row's device logit-bias row from `row_bias` (the host phase array
  /// of that row's tentative state); callers set each row's Han offset.
  bool SetHanRows(const sampling::SamplerState& sampler,
                  GreedyPenaltyRows* rows,
                  std::span<const std::vector<float>* const> row_bias,
                  std::string* error_msg) const;
  /// Allocated only when concurrent decoding is first requested.
  mutable float* batch_logits_{nullptr};
  mutable Session::Control* batch_controls_{nullptr};
  mutable MtpCandidateLogits* batch_candidates_host_{nullptr};
  // Mapped descriptors, one slice per layer: GPU reads cannot race the host
  // preparing the next layer. ForwardBatch drains before reusing this table.
  mutable GdnBatchItem* batch_gdn_host_{nullptr};
  mutable GdnBatchItem* batch_gdn_{nullptr};
  mutable std::uint32_t batch_rows_{0};
  /// Rollback rows of a wide verification's later segments (ForwardWide).
  /// Only the session decoding alone verifies wide, and its Forward/Rollback
  /// pair completes before another pass, so the executor owns them. Segment
  /// s >= 1 uses wide_segments_[s - 1]: its own GDN update records and
  /// convolution/PLE prefix rows, and the convolution/PLE history at its
  /// start. Segment 0 reads the live state and stores its end to
  /// wide_state_ (one state per linear layer); the middle segments run on
  /// wide_state_ in place; the last one reads it and stores its end to the
  /// live state (GdnChain::store/store_to). Before the pass the live state is
  /// copied to wide_base_. So after the pass the live state holds every row
  /// (a full acceptance commits nothing), wide_state_ the last segment's
  /// start and wide_base_ the state before the pass (RollbackWide). For the
  /// Flash-Next geometry (36 linear layers) that is 45.7 MiB per segment
  /// past the first plus 216 MiB of wide_state_ and wide_base_ (108 MiB for
  /// FP16 state), 536 MiB at 64 rows (WideSegmentFloats, WideStateBytes),
  /// allocated by ReserveDecodeScratch or else on first use, and until then
  /// reserved with the other lazy scratch (DeferredScratchBytes).
  struct WideSegment {
    std::vector<RollbackRows> conv;   ///< per layer, linear layers only
    std::vector<RollbackRows> state;  ///< per layer, linear layers only
    std::vector<float*> conv_start;   ///< per layer
    RollbackRows ple;
    float* ple_start{nullptr};
  };
  mutable std::vector<WideSegment> wide_segments_;
  mutable std::vector<void*> wide_state_;  ///< per layer, linear layers only
  /// Per linear layer: the live state before the pending wide verification
  /// (the last segment writes the live state; RollbackWide restores a
  /// prefix that ends before the last segment from here).
  mutable std::vector<void*> wide_base_;
  /// Per linear layer: the convolution history before the pending wide
  /// pass; and the PLE history (or null without PLE). With wide_base_ they
  /// let a failed or cancelled ForwardWide undo itself (UndoWidePass).
  mutable std::vector<float*> wide_conv_base_;
  mutable float* wide_ple_base_{nullptr};
  /// The owner's states were copied to the bases for the pass in progress.
  mutable bool wide_bases_taken_{false};
  /// The pass in progress overwrote the owner's MTP target hidden rows
  /// (which no base keeps): a failure after that cannot be undone.
  mutable bool wide_hidden_written_{false};
  mutable std::vector<float*> wide_allocations_;
  mutable Session::Control* wide_controls_{nullptr};
  /// Rows of the completed wide verification, or 0.
  mutable std::uint32_t wide_rows_{0};
  /// The session whose pending speculative batch is wide (compared only).
  mutable const Session* wide_owner_{nullptr};
  std::uint32_t copy_rows_cap_{kWideRows};
  /// Compact sampled candidates of a wide verification's rows.
  mutable std::vector<std::vector<sampling::LogitCandidate>> wide_candidates_;
  bool EnsureWideSegments(std::uint32_t segments, std::string* error) const;
  [[nodiscard]] std::size_t WideSegmentFloats() const;
  [[nodiscard]] std::size_t WideStateBytes() const;
  bool ForwardBatchImpl(std::span<const BatchItem> items, bool wide,
                        std::string* error) const;
  /// Commits or cuts back the recurrent, convolution and PLE state of a
  /// pending wide batch of `n` rows to `keep` (Rollback).
  bool RollbackWide(Session& session, std::uint32_t keep, std::uint32_t n,
                    std::string* error_msg) const;
  mutable const float* selected_logits_{nullptr};
  [[nodiscard]] const float* VerificationLogits() const {
    return selected_logits_ != nullptr ? selected_logits_ : s_.logits;
  }
  std::uint32_t mask_words_{0};
  /// Session capacity the sparse-mask rows and score scratch are sized for:
  /// max(native context, Options::max_context).
  std::uint32_t context_capacity_{0};
  /// YaRN constants every rope launch receives (disabled: original path).
  YarnRope yarn_{};
  /// Bounded score scratch, shared by sequential selector chunks.
  std::size_t select_score_floats_{0};
  std::vector<void*> allocations_;
  /// Coherent pinned storage, read directly by the GPU through s_.ple_emb.
  /// Reused only after the preceding forward has drained its stream.
  mutable hip::HostAllocations host_allocations_;
  float* host_emb_{nullptr};
  /// KVarN prompt-chunk staging, one layer at a time: K and V rows of
  /// max_batch + kKvarnCellTokens positions (a chunk and its cell lead).
  __half* kvarn_staging_k_{nullptr};
  __half* kvarn_staging_v_{nullptr};
  mutable std::vector<std::uint32_t> host_rows_;
  mutable std::vector<NgramGatherOwner> ngram_owners_;
  mutable bool ple_pending_{false};
  /// The rows a prefill chunk reads are a pure function of its tokens and
  /// the n-gram history before them, so prefetched rows are claimed only by
  /// a batch with that history whose tokens extend, or are extended by, the
  /// prefetched ones, whichever session it belongs to. A claim copies them
  /// into host_emb_, whose stable address is retained by captured graphs.
  struct PlePrefetch {
    bool pending{false};  ///< read in flight
    bool ready{false};    ///< rows complete in `rows`
    /// Leading batch tokens whose rows WaitPle collects from `rows`.
    std::size_t claimed{0};
    /// The batch extends past `tokens`; the table reads its remaining rows.
    bool tail{false};
    NgramHistory before;
    NgramHistory after;
    std::vector<std::int32_t> tokens;
    std::vector<float> rows;
  };
  mutable PlePrefetch prefetch_;
  mutable std::span<const std::int32_t> prefetch_next_;
  // Pinned host staging the launched (or captured) work reads and writes.
  Session::Control* control_host_{nullptr};
  std::int32_t* tokens_host_{nullptr};
  std::uint32_t* counts_host_{nullptr};
  std::int32_t* tiles_host_{nullptr};           ///< routed tile map staging
  mutable std::uint32_t routed_max_rows_{0};    ///< 0 = no readback yet
  mutable std::uint32_t routed_n_tiles_{0};     ///< routed_tile_rows_ tiles
  mutable std::uint32_t routed_wide_tiles_{0};  ///< prefill 128-row tiles
  mutable std::uint32_t routed_tile_rows_{48};  ///< token rows per tile
  mutable int routed_tile_cols_{0};
  float* logits_host_{nullptr};
  /// Scoring passes: max_score_rows() head rows on the device, and
  /// max_batch() targets and results on the device and pinned host,
  /// allocated on first use (EnsureScoreBuffers). score_pass_ routes the head
  /// of the running Forward into score_logits_.
  mutable float* score_logits_{nullptr};
  /// DFlash-2 taps (Options::dflash_layers): dflash_rows rows of
  /// [layers][hidden]; null without a drafter.
  float* dflash_taps_{nullptr};
  mutable std::uint32_t dflash_tap_first_{0};
  mutable std::uint32_t dflash_tap_rows_{0};
  /// Whether layer `il` is a tap layer, and its slot in a tap row.
  [[nodiscard]] std::optional<std::uint32_t> DFlashTapSlot(
      std::uint32_t il) const noexcept;
  /// Writes the taps of tap layer `il` for pass rows [first, first + rows)
  /// of `res` (the materialized post-layer residual of every row) to buffer
  /// rows [0, rows). Device work only: graph replays repeat it, so the pass
  /// entry points (Forward, ForwardBatchImpl) record dflash_tap_*_.
  void CaptureDFlashTaps(std::uint32_t il, const float* res,
                         std::uint32_t first, std::uint32_t rows) const;
  mutable std::int32_t* score_targets_{nullptr};
  mutable std::int32_t* score_targets_host_{nullptr};
  mutable ScoredLogprob* score_results_{nullptr};
  mutable ScoredLogprob* score_results_host_{nullptr};
  bool EnsureScoreBuffers(std::string* error_msg) const;
  /// Reduces head rows [0, rows) of score_logits_ into results [first, ...)
  /// against targets [first, ...) (ScoreLogprobs).
  bool ScoreHeadRows(std::uint32_t first, std::uint32_t rows,
                     std::string* error_msg) const;
  /// ForwardScorePack: pinned per-session controls and the shared MoE
  /// output rows (max_batch() rows), allocated on first use.
  mutable Session::Control* score_controls_{nullptr};
  mutable float* score_moe_out_{nullptr};
  mutable bool score_pass_{false};
  std::int32_t* mtp_token_host_{nullptr};
  MtpCandidateLogits* mtp_candidates_host_{nullptr};
  /// The model geometry allows the wide mixer route (see Combine).
  bool wide_mixer_{false};
  /// A GGUF decode combine left to the next mixer's one-launch HcMixQ8Fused
  /// (see Combine): HcCombineQ8_1's operands when Combine ran.
  struct PendingCombine {
    const DeviceMixer* mixer{nullptr};
    float* res{nullptr};
    const float* gamma{nullptr};
    float* block_out{nullptr};
    const float* inject{nullptr};
    std::uint32_t inject_parts{1};
    float* xn{nullptr};
    void* xn_q8{nullptr};
    std::uint32_t n{0};
    /// block_out is the decode MoE epilogue's, still to be computed from
    /// its slot rows (moe_vec_pending when Combine ran).
    bool moe{false};
  };
  /// Set by the forward around HcMix: the first weight the mixer's consumer
  /// reads, warmed by the fused mixer's idle blocks (HcFusedMix::next).
  mutable const DeviceTensor* mix_next_{nullptr};
  /// Moe's router also built exl3_'s routed decode tiles for its IDs; the
  /// following Exl3Experts consumes (and clears) it.
  mutable bool exl3_tiles_ready_{false};
  /// An EXL3 prefill combine that wrote the F16 norm and s_.xn_scale but no
  /// F32 s_.xn: its residual, gamma and rows, for the next mixer to
  /// recompute the norm from (or materialize it into s_.xn).
  struct DeferredNorm {
    const float* res{nullptr};
    const float* gamma{nullptr};
    std::uint32_t rows{0};
  };
  /// Every trunk mixer has a Q8_0 down copy (DeviceMixer::down_q8): EXL3
  /// prefill combines then emit tiled Q8 norms instead of F16.
  bool hc_down_q8_{false};
  struct PendingExl3Moe {
    const DeviceLayer* layer{nullptr};
    std::uint32_t rows{0};
  };
  /// Set by Attention for KvarnAttention: the queries are already in the
  /// KVarN frame (AttentionQueryRows), and the output gate is read from the
  /// packed s_.qg rows (attn_gate_stride_) instead of s_.attn_gate.
  mutable bool attn_q_rotated_{false};
  mutable std::uint32_t attn_gate_stride_{0};
  mutable unsigned q8_slot_{0};
  /// Producer-written Q8_1 rows (see ReadyQ8): source, rows and width.
  struct ReadyRows {
    const float* src{nullptr};
    const void* data{nullptr};
    std::uint32_t n{0};
    std::uint32_t k{0};
  };
  /// Replays `keep` of the deferred n-token speculative batch into every
  /// recurrent state (nothing for n <= 1). With `conv_restored` and a proper
  /// prefix of a narrow batch, the same launch may also copy every layer's
  /// convolution history row back; it then sets *conv_restored.
  bool CommitGdnStates(Session& session, std::uint32_t keep, std::uint32_t n,
                       std::string* error_msg,
                       bool* conv_restored = nullptr) const;
  /// Keeps all of a speculative batch that was never rolled back (before a
  /// new forward overwrites its records).
  bool CommitPendingSpeculation(Session& session, std::string* error_msg) const;
  /// Rows of `x` a producer epilogue rotated into exl3_.rotated_input for the
  /// decode projections `consumers` (slab c for consumer c); consumed by the
  /// first matching TakeExl3Rotated, cleared whenever HcMix rewrites mixed.
  struct Exl3RotatedRows {
    const float* x{nullptr};
    std::uint32_t rows{0};
    std::uint32_t count{0};
    const quant::exl3::DeviceLinear* consumers[gufo::hip::kExl3FastMaxGroup]{};
  };
  /// What the activation staging buffers hold, so a later reader of the
  /// same rows skips its conversion pass. Each entry names its source by
  /// address: anything that rewrites the source clears it, and a pass never
  /// inherits one (ResetPassState). A cleared entry only costs a recompute
  /// of identical rows.
  struct StagingCache {
    // What s_.x_q8t / s_.x_half currently hold (input pointer, rows, cols,
    // and the half type).
    const float* q8t_src{nullptr};
    std::uint32_t q8t_rows{0};
    std::size_t q8t_cols{0};
    /// Layout of what q8t_src names in s_.x_q8t: true for the W8A8 tiles
    /// (QuantizeQ8Tiled, SwigluQ8Tiled, the F16 HC epilogue), false for
    /// qfn_mmq_quantize_q8_1 rows (QuantizeBatch and the batch epilogues).
    /// A reader reuses the buffer only in its own layout.
    bool q8t_tiled{false};
    const float* half_src{nullptr};
    std::uint32_t half_rows{0};
    std::size_t half_cols{0};
    bool half_bf16{false};
    /// Producer-written Q8_1 rows of xn and mixed (ReadyQ8).
    ReadyRows xn_q8_ready;
    ReadyRows mixed_q8_ready;
    /// Producer-rotated EXL3 decode rows (NoteExl3Rotated).
    Exl3RotatedRows exl3_rotated;
    /// See Exl3PrefillRotated.
    Exl3PrefillRotated exl3_prefill_rotated;
    /// Set by GatedDense when s_.shexp_half holds the SwiGLU rows its F16
    /// down projection reads.
    bool shexp_half_ready{false};
    void Reset() { *this = {}; }
  };
  mutable StagingCache staging_;
  /// Work and permissions one step of a pass leaves to the next one: a
  /// deferred combine, MoE epilogue, residual update or norm, and inject
  /// partials. Each is consumed inside the pass that set it; a pass never
  /// inherits one (ResetPassState).
  struct PassHandoff {
    /// A GGUF decode combine left to the next fused mixer (Combine).
    PendingCombine pending_combine;
    /// Set by Moe when its epilogue is left for the combine that follows.
    bool moe_pending{false};
    /// Set by a decode Moe whose MoeEpilogue was left to the Combine that
    /// follows (moe_defer_ok): it folds it into the next fused mixer or
    /// launches it first.
    bool moe_vec_pending{false};
    /// Set by the forward around a decode Moe whose next Combine joins the
    /// next layer's fused mixer.
    bool moe_defer_ok{false};
    /// Set before an EXL3 prefill MoE whose output only the next combine
    /// reads: the MoE then leaves its expert sum to that combine
    /// (exl3_moe_pending), which forms it per token in LDS.
    bool exl3_moe_defer{false};
    PendingExl3Moe exl3_moe_pending{};
    /// An EXL3 prefill combine's residual update left out of `res`.
    PendingResidual exl3_res_pending{};
    /// Set before an attention-side combine whose FFN combine fuses the MoE
    /// epilogue: that combine may then leave its residual update to the next
    /// one (res_deferred), which reads s_.block_out and s_.hc_defer_w.
    bool defer_residual{false};
    bool res_deferred{false};
    /// Set by a combine that wrote s_.xn_half / s_.xn_q8t instead of s_.xn.
    bool xn_half{false};
    /// The F16 norm an EXL3 prefill combine left without F32 s_.xn.
    DeferredNorm xn_deferred{};
    /// The norm (residual, gamma, rows) whose tiled Q8 rows an EXL3 prefill
    /// combine left in s_.xn_q8t for the next mixer's W8A8 down projection.
    DeferredNorm xn_q8t_norm{};
    /// Set by CombineBatch when it published xn's Q8_1 rows (xn_q8_ready or
    /// q8t_src == xn); HcMixBatch(normed) trusts them only then and clears
    /// it. Anything that rewrites xn in between clears it.
    bool xn_q8_combined{false};
    /// Partial sums per inject logit the last HcMix left in s_.inject.
    std::uint32_t inject_parts{1};
    /// Inject weights whose partials the last combine already wrote to
    /// s_.inject, so the following HcMix skips its inject pass.
    const float* inject_fused{nullptr};
    void Reset() { *this = {}; }
  };
  mutable PassHandoff handoff_;
  /// Forgets every staging entry and hand-off at the entry of a whole pass:
  /// nothing a previous (possibly failed or cancelled) pass left applies.
  void ResetPassState() const {
    staging_.Reset();
    handoff_.Reset();
  }
  /// Whether the GDN epilogue rotates ssm_out's prefill input itself.
  /// Always on; ExecutorTestAccess turns it off to compare the separate
  /// rotation bit for bit.
  bool exl3_producer_rotation_{true};
  /// The FP16 slab (and its elements) main-stream EXL3 dense prefill
  /// rotates its input into.
  [[nodiscard]] std::pair<std::uint16_t*, std::size_t> Exl3DenseRotationSlab()
      const noexcept;
  /// Slabs for `rows` (1..8) decode rows of the given complete EXL3 fast-path
  /// projections (equal k and rate), or count 0 when they do not apply.
  [[nodiscard]] Exl3InputSlabs Exl3Slabs(
      std::span<const DeviceTensor* const> consumers, std::uint32_t rows) const;
  /// Records that a producer wrote `slabs` from rows of `x`.
  void NoteExl3Rotated(const Exl3InputSlabs& slabs, const float* x,
                       std::uint32_t rows,
                       std::span<const DeviceTensor* const> consumers) const;
  /// The slabs NoteExl3Rotated recorded for exactly these consumers, rows
  /// and x (then forgotten), or null.
  [[nodiscard]] const std::uint16_t* TakeExl3Rotated(
      const float* x, std::uint32_t rows,
      std::span<const DeviceTensor* const> consumers) const;
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN4EXP_RUNTIME_EXECUTOR_HPP_
