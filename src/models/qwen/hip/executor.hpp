#ifndef GUFO_MODELS_QWEN_HIP_EXECUTOR_HPP_
#define GUFO_MODELS_QWEN_HIP_EXECUTOR_HPP_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "src/core/adapt/lora_registry.hpp"
#include "src/core/quant/exl3/reference.hpp"
#include "src/core/text_sampling_defaults.hpp"
#include "src/families/qwen/tokenizer.hpp"
#include "src/models/qwen/abliteration.hpp"
#include "src/models/qwen/continuation_hooks.hpp"
#include "src/models/qwen/forward.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/model_config.hpp"
#include "src/models/qwen/state.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include "src/core/hip/detail/hip_graph_decode_executor.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/kv_block_session.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"
#include "src/models/qwen/hip/lora.hpp"
#include "src/models/qwen/hip/model_programs.hpp"
#include "src/models/qwen/hip/ops/abliteration.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/kvarn.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen/hip/prompt_hidden_buffer.hpp"
#include "src/models/qwen/vision/device_input.hpp"

namespace gufo::core::speculative {
class ISpeculativeTargetExecutor;
struct LoadedDraft;
struct SampledVerificationResult;
}  // namespace gufo::core::speculative

namespace gufo::hip {

class QwenPrefillCancelled final : public std::runtime_error {
public:
  QwenPrefillCancelled() : std::runtime_error("Qwen prefill cancelled") {}
};

class HipblasLtGemm;
class QwenGpuExecutor;

struct QwenGpuBatchItem {
  QwenGpuExecutor* executor{nullptr};
  tokenization::TokenId token_id{0};
  std::uint32_t position{0};
};

struct QwenGpuVerificationItem {
  QwenGpuExecutor* executor{nullptr};
  std::span<const tokenization::TokenId> tokens;
  std::uint32_t position{0};
  bool capture_logits{false};
};

struct QwenGpuWeightRegion {
  // Original reader address for tensor offsets; host_copy owns GPU-visible
  // immutable bytes, backed by transparent huge pages when available.
  const void* host_data{nullptr};
  void* device_data{nullptr};
  void* host_copy{nullptr};
  std::size_t size{0};
  // Windows placement: device_data is a hipMalloc allocation uploaded from the
  // mapping, and host_copy stays null. Mapped registration remains the Linux
  // default; the loader probes support at runtime.
  bool owns_device_allocation{false};
};

struct QwenGpuMemoryUsage {
  std::size_t request_state_bytes{0};
  std::size_t temporary_scratch_bytes{0};

  [[nodiscard]] std::size_t TotalBytes() const noexcept {
    return request_state_bytes + temporary_scratch_bytes;
  }
};

/// Immutable GPU-visible Qwen model resources shared by executor sessions.
class QwenGpuModel {
public:
  QwenGpuModel(std::shared_ptr<const core::GgufReader> reader,
               models::QwenModelWeights weights,
               std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
               std::vector<QwenGpuWeightRegion> weight_regions,
               std::shared_ptr<models::qwen::vision::Encoder> vision = {},
               void* rotation_signs = nullptr, std::size_t exl3_bytes = 0,
               std::shared_ptr<const models::qwen::AbliterationProfile>
                   abliteration = {},
               float* abliteration_directions = nullptr,
               sampling::TextModelPreset sampling_preset =
                   sampling::TextModelPreset::kUnspecified,
               std::unique_ptr<const QwenLoraDevice> lora = nullptr);
  ~QwenGpuModel();

  QwenGpuModel(const QwenGpuModel&) = delete;
  QwenGpuModel& operator=(const QwenGpuModel&) = delete;
  QwenGpuModel(QwenGpuModel&&) = delete;
  QwenGpuModel& operator=(QwenGpuModel&&) = delete;

  /// `abliteration_profile`: the one profile file of
  /// `--abliteration-profiles` (no `trigger`), bound to this artifact's
  /// identity and the `writer-before-residual` placement. Empty loads none and
  /// allocates nothing. `lora`: LoRA adapters (`--lora name=path[:scale]`),
  /// resolved on models::qwen::AdaptationSchemaFor and uploaded once;
  /// sessions select them (QwenGpuExecutor::ConfigureLora). None allocates
  /// nothing.
  [[nodiscard]] static std::shared_ptr<const QwenGpuModel> CreateFromGguf(
      std::shared_ptr<const core::GgufReader> reader,
      std::string* error_msg = nullptr,
      std::shared_ptr<models::qwen::vision::Encoder> vision = {},
      const std::string& abliteration_profile = {},
      std::span<const adapt::LoraSpec> lora = {});

  /// The loaded LoRA adapters; null without any.
  [[nodiscard]] std::shared_ptr<const adapt::LoraRegistry> Loras()
      const noexcept {
    return lora_ ? lora_->registry() : nullptr;
  }
  /// Their device residency; null without any.
  [[nodiscard]] const QwenLoraDevice* LoraDevice() const noexcept {
    return lora_.get();
  }
  const QwenTermPlans& Terms() const { return terms_; }
  /// Every loaded adapter stacked in load order at its `--lora` scale (the
  /// CLI's prompt and bench); null without any. Throws
  /// std::invalid_argument for unknown or repeated adapter names.
  [[nodiscard]] std::shared_ptr<const adapt::SessionLoras> AllLoras() const;

  /// The loaded runtime projection profile, or null.
  [[nodiscard]] const models::qwen::AbliterationProfile* Abliteration()
      const noexcept {
    return abliteration_.get();
  }
  /// Writer and residual projections bound to the loaded direction table.
  [[nodiscard]] const QwenAbliterationPlan& RowTerms() const noexcept {
    return row_terms_;
  }

  [[nodiscard]] const std::shared_ptr<models::qwen::vision::Encoder>&
  VisionEncoder() const noexcept {
    return vision_;
  }
  [[nodiscard]] const models::QwenModelWeights& GetWeights() const noexcept {
    return weights_;
  }
  [[nodiscard]] const tokenization::QwenTokenizer& GetTokenizer()
      const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] const models::qwen::ModelConfig& GetConfig() const noexcept {
    return weights_.config;
  }
  /// The sampling preset the artifact declares through its chat template
  /// (models::qwen::SamplingPresetOf).
  [[nodiscard]] sampling::TextModelPreset SamplingPreset() const noexcept {
    return sampling_preset_;
  }
  [[nodiscard]] std::size_t GetWeightRegionCount() const noexcept {
    return weight_regions_.size();
  }
  [[nodiscard]] std::size_t GetResidentBytes() const noexcept;

private:
  // Keep the mapped GGUF storage alive until every registered region is
  // released.
  std::shared_ptr<const core::GgufReader> reader_;
  models::QwenModelWeights weights_;
  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer_;
  std::vector<QwenGpuWeightRegion> weight_regions_;
  std::shared_ptr<models::qwen::vision::Encoder> vision_;
  // Device copy of the packed rotation signs the weight layers point at.
  void* rotation_signs_{nullptr};
  // Device bytes of the EXL3 projections (QwenModelWeights::exl3_storage).
  std::size_t exl3_bytes_{0};
  std::shared_ptr<const models::qwen::AbliterationProfile> abliteration_;
  float* abliteration_directions_{nullptr};
  QwenAbliterationPlan row_terms_;
  std::unique_ptr<const QwenLoraDevice> lora_;
  QwenTermPlans terms_;
  friend class QwenGpuExecutor;
  QwenModelPrograms programs_;
  sampling::TextModelPreset sampling_preset_{
      sampling::TextModelPreset::kUnspecified};
};

class QwenGpuSnapshot final {
public:
  ~QwenGpuSnapshot();

  QwenGpuSnapshot(const QwenGpuSnapshot&) = delete;
  QwenGpuSnapshot& operator=(const QwenGpuSnapshot&) = delete;
  QwenGpuSnapshot(QwenGpuSnapshot&&) = delete;
  QwenGpuSnapshot& operator=(QwenGpuSnapshot&&) = delete;

  [[nodiscard]] std::size_t PayloadBytes() const noexcept {
    return payload_bytes_ + vision_layout_.images.size() *
                                sizeof(models::qwen::vision::ImageGrid);
  }
  [[nodiscard]] std::uint32_t ValidContext() const noexcept {
    return valid_context_;
  }
  [[nodiscard]] QwenKvCacheStorage KvStorage() const noexcept {
    return kv_storage_;
  }
  [[nodiscard]] QwenRecurrentStateStorage RecurrentStateStorage()
      const noexcept {
    return recurrent_state_storage_;
  }
  [[nodiscard]] std::size_t CompactPayloadBytes() const;
  /// KVarN: the tail base of the rows a compact payload holds
  /// (KvarnRowsAt); zero for other KV.
  [[nodiscard]] std::uint32_t CompactKvarnBase() const;
  [[nodiscard]] std::size_t SerializeCompact(
      std::span<std::uint8_t> destination) const;
  [[nodiscard]] static models::qwen::vision::RopeLayout ReadRopeLayout(
      std::span<const std::uint8_t> payload);

private:
  QwenGpuSnapshot() = default;

  void* d_kv_f32_{nullptr};
  void* d_kv_f16_{nullptr};
  void* d_ssm_conv_{nullptr};
  void* d_ssm_deltanet_{nullptr};
  std::size_t kv_elements_per_plane_{0};
  std::size_t conv_elements_{0};
  std::size_t deltanet_elements_{0};
  std::size_t conv_elements_per_layer_{0};
  std::size_t deltanet_elements_per_layer_{0};
  std::uint32_t num_layers_{0};
  std::uint32_t attention_layers_{0};
  std::uint32_t full_attention_interval_{0};
  std::uint32_t kv_width_{0};
  std::uint32_t max_context_{0};
  std::uint32_t valid_context_{0};
  std::size_t payload_bytes_{0};
  // KVarN: d_kv_f16_ holds the records then the FP16 rows (kvarn_bytes_).
  std::size_t kvarn_bytes_{0};
  std::size_t kvarn_record_bytes_{0};
  KvarnTail kvarn_tail_;
  QwenKvCacheStorage kv_storage_{QwenKvCacheStorage::kFp32};
  QwenRecurrentStateStorage recurrent_state_storage_{
      QwenRecurrentStateStorage::kFp32};

  friend class QwenGpuArena;
  friend class QwenGpuExecutor;
  models::qwen::vision::RopeLayout vision_layout_;
};

/// Shared decode-lifetime workspaces over stable arena allocations.
struct QwenDecodeScratch {
  std::span<float> hidden;
  std::span<float> normed;
  std::span<float> logits;
  std::span<hip_bfloat16> bf16;
  std::span<hip_bfloat16> weight_bf16;
  std::span<std::uint32_t> prompt_tokens;

  /// Aliases the first element of QwenSsmScratch::alpha. It is legal only
  /// after all layer execution has completed, during the sampling/output epoch.
  std::span<std::uint32_t> sampled_token;
  std::span<std::uint32_t> host_tokens, host_positions, host_predictions;
};

struct QwenAttentionScratch {
  std::span<float> q;
  std::span<float> k;
  std::span<float> v;
  std::span<float> output;
  std::span<float> split_k;
};

struct QwenSsmScratch {
  std::span<QwenBatchSequence> sequences;
  QwenBatchSequence* device_sequences;
  std::span<float> qkv;
  std::span<float> conv_out;
  std::span<float> gate;
  std::span<float> out;
  std::span<float> alpha;
  std::span<float> beta;
};

struct QwenFfnScratch {
  std::span<float> gate;
  std::span<float> up;
  std::span<float> activation;
  std::span<float> out;
};

/// Typed non-owning capability views over stable Qwen GPU arena allocations.
/// The nested aggregates carry element counts without owning memory or changing
/// any address used by kernels or graph capture.
struct QwenGpuScratchView {
  QwenDecodeScratch decode;
  QwenAttentionScratch attention;
  QwenSsmScratch ssm;
  QwenFfnScratch ffn;
};

static_assert(std::is_trivially_copyable_v<QwenDecodeScratch>);
static_assert(std::is_trivially_copyable_v<QwenAttentionScratch>);
static_assert(std::is_trivially_copyable_v<QwenSsmScratch>);
static_assert(std::is_trivially_copyable_v<QwenFfnScratch>);
static_assert(std::is_trivially_copyable_v<QwenGpuScratchView>);
static_assert(std::is_same_v<decltype(QwenDecodeScratch::sampled_token),
                             std::span<std::uint32_t>>);

template<typename T>
[[nodiscard]] constexpr T* OffsetIfPresent(T* pointer,
                                           std::size_t offset) noexcept {
  return pointer == nullptr ? nullptr : pointer + offset;
}

/// Preallocated, zero-allocation GPU execution arena on gfx1151.
/// The buffers of one forward pass that grow with its rows: activations,
/// projections and the BF16/Q8 GEMM inputs. Their contents live for one pass
/// only. A session owns a set; with a QwenSharedPassScratch its own set holds
/// only the rows of a single-token decode, and wider passes lease the shared
/// set, which holds the widest pass's rows for every session.
struct QwenPassScratchSet {
  std::unique_ptr<std::uint32_t[]> host_rows;
  std::unique_ptr<QwenBatchSequence[]> sequences;
  QwenBatchSequence* device_sequences{};
  std::size_t rows{0};
  float* hidden{nullptr};
  float* normed{nullptr};
  float* q{nullptr};
  float* k{nullptr};
  float* v{nullptr};
  float* attn_out{nullptr};
  float* ffn_gate{nullptr};
  float* ffn_up{nullptr};
  float* ffn_act{nullptr};
  float* ffn_out{nullptr};
  float* ssm_qkv{nullptr};
  float* conv_out{nullptr};
  float* ssm_gate{nullptr};
  float* ssm_out{nullptr};
  void* bf16{nullptr};
  void* q8_act{nullptr};
  /// The largest layer weight in BF16 (prefill dequantization, packed batch
  /// FFN); rows do not change it. Null in a session set that leases.
  hip_bfloat16* weights_bf16{nullptr};

  [[nodiscard]] static QwenPassScratchSet Allocate(
      const models::qwen::ModelConfig& config, std::size_t rows, bool weights);
  [[nodiscard]] static std::size_t Bytes(
      const models::qwen::ModelConfig& config, std::size_t rows, bool weights);
  void Free() noexcept;
};

/// One pass scratch set for every session of a runner, leased by one pass at
/// a time (passes run one at a time). The next lessee's stream waits for the
/// previous pass's work on it. Leasing it while leased is a scheduling error
/// and throws.
class QwenSharedPassScratch {
public:
  QwenSharedPassScratch(const models::qwen::ModelConfig& config,
                        std::uint32_t max_context);
  ~QwenSharedPassScratch();
  QwenSharedPassScratch(const QwenSharedPassScratch&) = delete;
  QwenSharedPassScratch& operator=(const QwenSharedPassScratch&) = delete;

  [[nodiscard]] std::size_t rows() const noexcept { return set_.rows; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
  friend class QwenGpuArena;
  QwenPassScratchSet set_;
  std::size_t bytes_{0};
  hipEvent_t released_{nullptr};
  std::atomic<bool> leased_{false};
};

class QwenGpuArena {
public:
  /// FP16 attention rows live in a KV block pool. Without `kv_pool` the
  /// arena makes its own, sized to the context, and holds all of it. With a
  /// pool shared by other arenas it starts empty and maps blocks as passes
  /// write (EnsureKvRows), returning them on Reset.
  static std::uint32_t PassRows(std::uint32_t context);
  explicit QwenGpuArena(
      const models::qwen::ModelConfig& config, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production(),
      std::shared_ptr<QwenSharedPassScratch> shared_scratch = nullptr,
      std::shared_ptr<KvBlockPool> kv_pool = nullptr);
  ~QwenGpuArena();

  QwenGpuArena(const QwenGpuArena&) = delete;
  QwenGpuArena& operator=(const QwenGpuArena&) = delete;
  QwenGpuArena(QwenGpuArena&&) noexcept;
  QwenGpuArena& operator=(QwenGpuArena&&) noexcept;

  void Reset();
  /// Pins the live recurrent state for rollback. Neither save nor restore
  /// copies anything: the state lives in one of two buffers, and the first
  /// pass after either call reads the pinned buffer and writes the other one.
  void SaveState(std::uint32_t valid_context);
  void RestoreState();
  /// Names the buffers one recurrent-state pass reads and writes. Call exactly
  /// once per forward, replay or prefill pass, before its first launch; every
  /// launch of the pass then writes `*_out`, so the pinned buffer survives
  /// until the next SaveState.
  [[nodiscard]] QwenRecurrentStateIo BeginRecurrentWrite();
  /// Buffer indices of the most recent BeginRecurrentWrite, for graph keys.
  [[nodiscard]] std::uint64_t RecurrentIoIdentity() const noexcept;
  [[nodiscard]] bool BeginSsmReplayCapture();
  void DisableSsmReplayCapture();
  void MarkSsmReplayPosition(std::uint32_t position,
                             bool end_of_launch = true) noexcept;
  std::vector<std::uint8_t> replay_ends_;
  [[nodiscard]] bool CanReplaySsmPosition(
      std::uint32_t position) const noexcept;
  [[nodiscard]] SsmReplayCapture GetSsmReplayCapture() const noexcept;
  [[nodiscard]] bool IsSsmReplayCaptureActive() const noexcept {
    return replay_capture_active_;
  }
  [[nodiscard]] const float* GetReplayQkv(std::uint32_t layer,
                                          std::uint32_t position) const;
  [[nodiscard]] const float* GetReplayAlpha(std::uint32_t layer,
                                            std::uint32_t position) const;
  [[nodiscard]] const float* GetReplayBeta(std::uint32_t layer,
                                           std::uint32_t position) const;

  float* d_hidden{nullptr};
  float* d_normed{nullptr};
  float* d_q{nullptr};
  float* d_k{nullptr};
  float* d_v{nullptr};
  float* d_attn_out{nullptr};
  float* d_ffn_gate{nullptr};
  float* d_ffn_up{nullptr};
  float* d_ffn_act{nullptr};
  float* d_ffn_out{nullptr};
  float* d_ssm_qkv{nullptr};
  float* d_conv_out{nullptr};
  float* d_ssm_gate{nullptr};
  float* d_ssm_out{nullptr};
  float* d_alpha_buf{nullptr};
  float* d_beta_buf{nullptr};
  // opt-c170-deltanet-rowsplit prologue scratch: 3 floats per (token, key head)
  // for the k/q norms and the unnormalized k . q, and 2 floats per (token,
  // value head) for the decay and beta gates.
  float* d_ssm_kq_scales{nullptr};
  float* d_ssm_alpha_beta{nullptr};
  float* d_logits{nullptr};
  void* d_attention_kv_f16{nullptr};
  float* d_kv_cache{nullptr};
  // Mirrors of the live recurrent buffers (see BeginRecurrentWrite); reassigned
  // whenever the live buffer changes, so snapshots and resets read and write
  // the current state without knowing about the rollback pair.
  float* d_ssm_conv_state{nullptr};
  void* d_ssm_deltanet_state{nullptr};
  std::uint32_t* d_prompt_tokens{nullptr};
  float* d_target_layer_features{nullptr};

  hipStream_t stream{nullptr};
  hipblasHandle_t hipblas_handle{nullptr};
  std::unique_ptr<HipblasLtGemm> hipblaslt_gemm;
  void* d_scratch_bf16{nullptr};
  float* d_split_k_attention{nullptr};

  /// EXL3 projection workspace of this session (X2a reference path), or
  /// null for GGUF weights. Allocated once by AllocateExl3, before any
  /// graph capture.
  [[nodiscard]] const quant::exl3::ReferenceScratch* Exl3Scratch()
      const noexcept;
  /// Allocates the EXL3 workspace for `max_input_width` (the widest
  /// projection input) and this arena's widest pass.
  void AllocateExl3(std::size_t max_input_width);
  hip_bfloat16* d_weights_bf16{nullptr};
  void* d_scratch_q8_act{nullptr};

  /// Session pass scratch rows with a shared pass scratch: a single-token
  /// decode; batched decode and verification lease the shared set.
  static constexpr std::uint32_t kSessionScratchRows = 64;
  /// Rows the current pass scratch holds: the shared set's while leased.
  [[nodiscard]] std::size_t GetScratchRows() const noexcept {
    return scratch_leased_ ? shared_scratch_->rows() : own_scratch_.rows;
  }
  [[nodiscard]] std::size_t GetOwnScratchRows() const noexcept {
    return own_scratch_.rows;
  }
  [[nodiscard]] float* GetOwnHidden() const noexcept {
    return own_scratch_.hidden;
  }
  [[nodiscard]] bool IsScratchLeased() const noexcept {
    return scratch_leased_;
  }
  /// Points this arena's pass buffers at the shared set until
  /// EndPassScratch. False, with nothing changed, without a shared set or
  /// when this arena holds it already (a nested pass). Throws
  /// std::logic_error when another arena holds it.
  [[nodiscard]] bool BeginPassScratch();
  void EndPassScratch() noexcept;

  [[nodiscard]] std::uint32_t GetMaxBatch() const noexcept {
    return max_batch_;
  }
  [[nodiscard]] std::uint32_t GetMaxContext() const noexcept {
    return max_context_;
  }
  /// Elements of one plane (K or V) of the attention cache: the whole pool
  /// for FP16 rows, this arena's context for the FP32 reference. The V plane
  /// starts this many elements after K.
  [[nodiscard]] std::size_t GetAttentionKvPlaneElements() const noexcept {
    // Qwen27B reaches 2^32 elements per plane at context 262144.
    const std::size_t rows =
        kv_pool_ != nullptr ? KvLayerTokens() : max_context_;
    return static_cast<std::size_t>(config_.FullAttentionLayerCount()) *
           config_.num_key_value_heads * rows * config_.head_dim;
  }
  /// Where this arena's FP16 rows sit in the pool; null (contiguous) for the
  /// FP32 reference cache.
  [[nodiscard]] KvBlockTable GetKvBlockTable() const noexcept {
    return kv_pool_ == nullptr
               ? KvBlockTable{}
               : KvBlockTable{d_kv_block_table_, KvLayerTokens()};
  }
  [[nodiscard]] std::span<const std::uint32_t> GetKvBlocks() const noexcept {
    return kv_blocks_;
  }
  /// True when the FP16 rows are blocks of a pool shared with other arenas.
  [[nodiscard]] bool SharesKvPool() const noexcept { return kv_shared_; }
  /// Shared pool: maps blocks for rows [0, end) before a pass writes them,
  /// from the reservation first (ReserveKvRows). Throws std::length_error,
  /// mapping nothing, when the pool falls short, and std::logic_error while
  /// a restore left entries unmapped. No-op for an own pool.
  void EnsureKvRows(std::uint32_t end);
  /// Prepares logical restore entries without allocating their pool blocks.
  /// Whole retained chunks can then be mapped directly; only copied rows
  /// need EnsureKvRestoreBlock. No execution may use an incomplete table:
  /// EnsureKvRows, ReserveKvRows and UploadKvTable throw until every entry
  /// is mapped, and TruncateKvRows or a reset drops the unmapped ones.
  void PrepareKvRestoreRows(std::uint32_t end);
  /// Gives an unmapped restore entry its own block, from the reservation
  /// first, for rows copied in rather than mapped. No-op for a mapped entry
  /// or an own pool. Throws std::length_error, leaving the entry unmapped,
  /// when the pool falls short.
  void EnsureKvRestoreBlock(std::uint32_t logical);
  static constexpr std::uint32_t kUnmappedKvBlock =
      ::gufo::hip::KvBlockSession::kUnmapped;
  /// Shared pool: returns the blocks past `rows` once queued passes finish.
  void TruncateKvRows(std::uint32_t rows);
  /// Shared pool: before a write of rows [first, end), gives every mapped
  /// block there that another owner (a checkpoint) also holds a private copy
  /// of the whole block, so the other owner's rows never change. Throws
  /// std::length_error when the pool has no block for a copy.
  void UnshareKvRows(std::uint32_t first, std::uint32_t end);
  /// Shared pool, during a restore whose earlier work on this arena has
  /// drained: maps logical block `logical` to pool block `block` (retained)
  /// instead of copying its rows, releasing the block it replaces, to the
  /// reservation when no one else holds it. UploadKvTable publishes it.
  void MapKvBlock(std::uint32_t logical, std::uint32_t block);
  /// Shared pool: uploads the whole block table on the arena stream.
  void UploadKvTable();
  /// Shared pool: holds back the blocks rows [0, rows) and `margin` more
  /// blocks need beyond those mapped, capped at the context plus one when
  /// writes from row `first` start inside a shared block (copy-on-write),
  /// replacing any earlier reservation.
  /// Throws std::length_error, holding nothing, when the pool lacks them.
  /// Returns the blocks reserved (zero for an own pool).
  std::uint32_t ReserveKvRows(std::uint32_t rows, std::uint32_t margin = 0,
                              std::uint32_t first = 0);
  /// Returns the unused reserved blocks to the pool; returns their count.
  std::uint32_t ReleaseKvReservation() noexcept {
    const auto unused = kv_reservation_.blocks();
    kv_reservation_.Reset();
    return unused;
  }
  [[nodiscard]] std::uint32_t GetKvReservedBlocks() const noexcept {
    return kv_reservation_.blocks();
  }
  /// Rows between consecutive layers of one attention KV plane (K or V),
  /// and that plane's base. FP16 rows: the pool's layer-major plane, whose
  /// rows the block table maps; FP32 reference: head-major rows.
  [[nodiscard]] std::size_t KvLayerPitchRows() const noexcept {
    return kv_pool_ != nullptr ? KvLayerTokens() : max_context_;
  }
  [[nodiscard]] std::uint8_t* KvPlaneBase(std::uint32_t plane) const;
  /// KVarN storage: quantized groups in the pool's record plane, the sink
  /// and the unquantized tail as FP16 rows of this arena (kvarn_layout.hpp).
  [[nodiscard]] bool UsesKvarn() const noexcept {
    return kvarn_.value_bits != 0;
  }
  [[nodiscard]] KvarnKvView GetKvarnView() const noexcept;
  /// Split partials of one KVarN attention launch of up to kKvarnMaxRows.
  [[nodiscard]] std::span<float> GetKvarnScratch() const noexcept {
    return {kvarn_.d_scratch, kvarn_.scratch_elements};
  }
  /// Before a pass writes rows [start, start + rows): quantizes, on
  /// `pass_stream`, every group that ended at or before `start`, and returns
  /// the plan the pass's layers follow (LaunchKvarnPassAttention). Throws
  /// std::logic_error for a pass the tail cannot hold.
  KvarnPassPlan PrepareKvarnPass(std::uint32_t start, std::uint32_t rows,
                                 hipStream_t pass_stream);
  /// The same for a prompt chunk (PlanKvarnPrefill): quantizes the groups
  /// that ended at or before `start` and records the tail after the chunk,
  /// whose layers quantize their own complete groups.
  KvarnPrefillPlan PrepareKvarnPrefill(std::uint32_t start, std::uint32_t rows,
                                       hipStream_t pass_stream);
  /// Per-layer staging rows of a prompt chunk (KvarnStagingRows).
  [[nodiscard]] std::span<std::uint16_t> GetKvarnStaging() const noexcept {
    return {kvarn_.d_staging, kvarn_.staging_elements};
  }
  [[nodiscard]] QwenRecurrentStateStorage GetRecurrentStateStorage()
      const noexcept {
    return policy_.recurrent_state_storage;
  }
  /// `shared_scratch`: the session's own pass scratch only
  /// (kSessionScratchRows); the shared set is the runner's. `shared_kv`: no
  /// FP16 KV rows; a shared pool holds them.
  [[nodiscard]] static QwenGpuMemoryUsage EstimateMemoryUsage(
      const models::qwen::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production(),
      bool shared_scratch = false, bool shared_kv = false);
  [[nodiscard]] static std::size_t ReplayBytes(
      const models::qwen::ModelConfig& config, std::size_t rows);
  [[nodiscard]] static std::size_t RecurrentStateBytes(
      const models::qwen::ModelConfig& config, QwenExecutionPolicy policy);
  [[nodiscard]] QwenGpuMemoryUsage GetMemoryUsage() const;
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      std::uint32_t valid_context) const;

  [[nodiscard]] std::unique_ptr<QwenGpuSnapshot> SaveSnapshot(
      std::uint32_t valid_context);
  void RestoreSnapshot(const QwenGpuSnapshot& snapshot);
  void RestoreCompactSnapshot(std::span<const std::uint8_t> payload,
                              std::uint32_t expected_valid_context);
  /// Throws std::logic_error past GetScratchRows(): a wide pass must lease
  /// the shared pass scratch first.
  [[nodiscard]] QwenGpuScratchView GetScratchView(std::size_t batch_size = 1);
  void SetTargetLayerCapture(std::span<const std::uint32_t> target_layer_ids);
  [[nodiscard]] std::span<const std::uint32_t> GetTargetLayerCapture()
      const noexcept {
    return target_layer_ids_;
  }
  [[nodiscard]] std::optional<std::size_t> GetTargetLayerCaptureIndex(
      std::uint32_t layer) const noexcept;

private:
  void FreeAll() noexcept;
  friend class models::qwen::ContinuationAdapter;
  friend class QwenGpuExecutor;
  void AllocateKvBlocks(std::shared_ptr<KvBlockPool> shared);
  void AllocateKvarn();
  void RequireOwnKvPool() const;
  // KVarN rows have no snapshot format until K2.
  void RequireSnapshotStorage() const;
  /// Token rows of one layer of the FP16 pool planes.
  [[nodiscard]] std::uint32_t KvLayerTokens() const noexcept {
    return kv_pool_->blocks() * kKvBlockTokens;
  }
  void AllocateRecurrentSnapshot();
  void SyncLivePointers() noexcept;
  void RequireReplayRows(std::size_t rows);
  [[nodiscard]] bool AllocateSsmReplayLog();
  std::size_t replay_rows_{kDefaultSsmReplayRows};
  void PointPassScratch(const QwenPassScratchSet& set) noexcept;

  models::qwen::ModelConfig config_;
  std::uint32_t max_context_;
  std::uint32_t max_batch_;
  QwenExecutionPolicy policy_;
  std::vector<std::uint32_t> target_layer_ids_;
  std::shared_ptr<KvBlockPool> kv_pool_;
  bool kv_shared_{false};
  ::gufo::hip::KvBlockSession BlockSession();
  std::vector<std::uint32_t> kv_blocks_;
  std::size_t kv_unmapped_blocks_{0};
  // Releases the mapped blocks of kv_blocks_[first, end) and uncounts the
  // unmapped ones; leaves that tail unordered for the caller to drop.
  void ReleaseMappedKvBlocks(std::size_t first) noexcept;
  std::uint32_t* d_kv_block_table_{nullptr};
  struct KvarnStorage {
    int value_bits{0};
    // K then V: [layer][kKvarnFp16Tokens][kv head][head_dim] FP16.
    std::uint16_t* d_rows{nullptr};
    std::size_t plane_elements{0};
    float* d_scratch{nullptr};
    std::size_t scratch_elements{0};
    std::uint16_t* d_staging{nullptr};
    std::size_t staging_elements{0};
    unsigned* d_counters{nullptr};
    KvarnTail tail;
  };
  KvarnStorage kvarn_;
  // Pinned copy of the device table, the source of its async uploads. Owned
  // by kv_block_table_host_ (long-term pinned, kept out of compaction).
  std::uint32_t* h_kv_block_table_{nullptr};
  std::unique_ptr<::gufo::hip::HostAllocations> kv_block_table_host_;
  KvBlockReservation kv_reservation_;
  // Buffer 0 comes from the constructor; buffer 1 is allocated by the first
  // SaveState. `live_recurrent_` holds the current state, `saved_recurrent_`
  // the pinned one (meaningful while has_saved_state_), `source_recurrent_`
  // the buffer the most recent pass read.
  std::array<float*, 2> d_ssm_conv_buffers_{};
  std::array<void*, 2> d_ssm_deltanet_buffers_{};
  std::uint8_t live_recurrent_{0};
  std::uint8_t saved_recurrent_{0};
  std::uint8_t source_recurrent_{0};
  float* d_ssm_replay_qkv_{nullptr};
  float* d_ssm_replay_alpha_{nullptr};
  float* d_ssm_replay_beta_{nullptr};
  std::uint32_t* d_ssm_replay_enabled_{nullptr};
  std::uint32_t saved_context_{0};
  std::uint32_t replay_last_position_{0};
  std::size_t replay_captured_positions_{0};
  bool has_saved_state_{false};
  bool replay_capture_active_{false};
  QwenPassScratchSet own_scratch_;
  struct Exl3Workspace;
  std::unique_ptr<Exl3Workspace> exl3_;
  std::shared_ptr<QwenSharedPassScratch> shared_scratch_;
  bool scratch_leased_{false};
};

/// End-to-end GPU model executor running directly on the gfx1151 RDNA 3.5 CUs.
class QwenGpuExecutor {
public:
  [[nodiscard]] std::unique_ptr<core::speculative::ISpeculativeTargetExecutor>
  MakeVerificationTarget();
  [[nodiscard]] core::speculative::LoadedDraft LoadDraft(
      std::string_view backend, const std::string& mtp_path,
      const std::string& dflash_path, std::uint32_t width,
      std::uint32_t minimum_width, std::string_view policy, bool use_vision);
  /// `pass_scratch`: a prompt-pass scratch shared with other executors; null:
  /// the executor owns a full set. `kv_pool`: a KV block pool shared with
  /// other executors, mapped as rows are written; null: an own pool holding
  /// the whole context.
  explicit QwenGpuExecutor(
      std::shared_ptr<const QwenGpuModel> model,
      std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production(),
      std::shared_ptr<QwenSharedPassScratch> pass_scratch = nullptr,
      std::shared_ptr<KvBlockPool> kv_pool = nullptr);
  ~QwenGpuExecutor();
  // Owns device allocations (the arena, abliteration settings).
  QwenGpuExecutor(const QwenGpuExecutor&) = delete;
  QwenGpuExecutor& operator=(const QwenGpuExecutor&) = delete;

  [[nodiscard]] static std::unique_ptr<QwenGpuExecutor> Create(
      std::shared_ptr<const QwenGpuModel> model,
      std::string* error_msg = nullptr, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());

  /// `lora` (`--lora`): adapters loaded with the model, every one stacked
  /// on the created session (QwenGpuModel::AllLoras).
  [[nodiscard]] static std::unique_ptr<QwenGpuExecutor> CreateFromGguf(
      std::shared_ptr<const core::GgufReader> reader,
      std::string* error_msg = nullptr, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production(),
      std::span<const adapt::LoraSpec> lora = {});

  /// Generates tokens auto-regressively on GPU with streaming callback.
  std::vector<tokenization::TokenId> Generate(
      std::span<const tokenization::TokenId> prompt_tokens,
      const models::GenerationOptions& options,
      const std::function<bool(tokenization::TokenId, std::string_view)>&
          on_token = nullptr);

  /// Continues generation from an exact retained prompt prefix.
  ///
  /// The executor state must represent prompt_tokens[0:cached_prefix_tokens].
  /// A zero prefix is a cold prefill over the complete prompt.
  std::vector<tokenization::TokenId> GenerateFromPrefix(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::size_t cached_prefix_tokens,
      const models::GenerationOptions& options,
      const std::function<bool(tokenization::TokenId, std::string_view)>&
          on_token = nullptr);

  [[nodiscard]] const models::qwen::ModelConfig& GetConfig() const noexcept {
    return weights_.config;
  }

  [[nodiscard]] const tokenization::QwenTokenizer& GetTokenizer()
      const noexcept {
    return *tokenizer_;
  }

  [[nodiscard]] const QwenGpuModel& GetModel() const noexcept {
    return *model_;
  }

  [[nodiscard]] const std::shared_ptr<const QwenGpuModel>& GetSharedModel()
      const noexcept {
    return model_;
  }

  [[nodiscard]] const QwenExecutionPolicy& GetExecutionPolicy() const noexcept {
    return policy_;
  }

  /// Selects this session's runtime projection settings (null OFF), resolved
  /// on the model's profile. Throws std::invalid_argument enabling it without
  /// a loaded profile. A change resets the session (computed rows of other
  /// settings never serve these); callers that track the session's state,
  /// such as a component-cache slot with a draft, invalidate it first and
  /// pass `state_reset` true after a successful invalidation. The settings
  /// are written in place to this session's device copy, which the decode
  /// graph reads at run time, so no graph key carries their values; the
  /// session reset still drops the captured graph, as every Reset() does.
  void ConfigureAbliteration(
      std::shared_ptr<const models::qwen::AbliterationSettings> settings,
      bool state_reset = false);
  [[nodiscard]] bool AbliterationEnabled() const noexcept {
    return abliteration_ != nullptr;
  }
  /// This session's effective settings while abliteration is ON, else null.
  [[nodiscard]] const models::qwen::AbliterationSettings* ActiveAbliteration()
      const noexcept {
    return abliteration_.get();
  }
  /// The device copy of ActiveAbliteration() the projection kernels read
  /// (AbliterationSettings::DeviceWords); null while OFF.
  [[nodiscard]] const float* AbliterationDeviceSettings() const noexcept {
    return abliteration_ ? abliteration_device_ : nullptr;
  }
  /// The same device settings while ON with a nonzero residual strength
  /// (AbliterationSettings::ResidualActive), else null: only such sessions
  /// launch the post-layer residual projection.
  [[nodiscard]] const float* AbliterationResidualDeviceSettings()
      const noexcept {
    return abliteration_ && abliteration_->ResidualActive()
               ? abliteration_device_
               : nullptr;
  }
  /// Selects this session's stacked LoRA adapters (the model's
  /// Loras()->Select; null or empty OFF). Throws std::invalid_argument
  /// without loaded adapters. A change resets the session unless
  /// `state_reset` (as ConfigureAbliteration); the selection's words are
  /// written in place to this session's device copy, which the decode graph
  /// reads at run time, and only a change of the adapted matrices drops the
  /// captured graph.
  void ConfigureLora(std::shared_ptr<const adapt::SessionLoras> loras,
                     bool state_reset = false);
  /// The session's stacked adapters while ON, else null.
  [[nodiscard]] const adapt::SessionLoras* ActiveLora() const noexcept {
    return lora_.get();
  }
  /// The LoRA hooks of a pass of this session alone over `rows` rows
  /// (inactive while OFF), on `stream` (default: the session's own).
  [[nodiscard]] QwenTerms LoraPass(hipStream_t stream = nullptr) const;
  /// Whether this session adapts the output head.
  [[nodiscard]] bool AdaptsHead() const noexcept;
  /// The head delta of the DFlash drafter's proposal rows (plain normed rows
  /// x, [rows][hidden]; logits [rows][vocab]) on `stream`, with a delta
  /// scratch of its own. Launches nothing unless AdaptsHead().
  void AddDraftHeadLora(const float* x, float* logits, std::uint32_t rows,
                        hipStream_t stream) const;
  using ActivationObserver =
      std::function<void(std::uint32_t, std::span<const float>)>;
  /// Standalone collector only: after each layer of a prompt pass, the
  /// residual row of the pass's final token (FP32, synchronous). Empty
  /// disables it. Not for serving: every layer synchronizes the stream.
  void SetActivationObserver(ActivationObserver observer) {
    if (observer)
      observer_row_.resize(weights_.config.hidden_size);
    activation_observer_ = std::move(observer);
  }

  /// Runs one single token forward step on GPU, returning next token ID.
  [[nodiscard]] tokenization::TokenId ForwardToken(
      tokenization::TokenId token_id, std::uint32_t pos,
      bool compute_logits = true);

  /// Advances two to eight independent retained sessions in one
  /// layer-synchronous decode step. Stateless projections share weight reads;
  /// every row still addresses its own KV cache and recurrent state.
  [[nodiscard]] static std::vector<tokenization::TokenId> ForwardTokenBatch(
      std::span<const QwenGpuBatchItem> items);
  /// Throws what ForwardTokenBatch would throw for this session's own row
  /// at `position` (reset failure, slot not ready, context exceeded), before
  /// any state changes. Callers use it to keep a bad lane out of a batch.
  void CheckBatchLane(std::uint32_t position) const {
    CheckReset();
    if (position >= arena_.GetMaxContext()) {
      throw std::length_error(
          "token position exceeds a batched Qwen session context");
    }
  }

  /// Runs batched prompt prefill on GPU, returning the first predicted token
  /// ID.
  [[nodiscard]] tokenization::TokenId ForwardPromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos = 0, bool compute_logits = true);

  /// Verifies a chunk of speculative draft candidate tokens in a single
  /// parallel prefill forward pass on the GPU.
  [[nodiscard]] std::vector<tokenization::TokenId> ForwardVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits = false);
  /// Shares exact projections across independent speculative chunks. Each
  /// sequence retains its own causal attention, recurrence and replay state.
  [[nodiscard]] static std::vector<std::vector<tokenization::TokenId>>
  ForwardVerificationBatch(std::span<const QwenGpuVerificationItem> items);
  void CommitVerificationChunk(
      std::span<const tokenization::TokenId> committed_tokens,
      std::uint32_t start_pos);
  [[nodiscard]] std::span<const float> GetVerificationHiddenStates()
      const noexcept {
    return h_verification_hidden_;
  }
  [[nodiscard]] std::span<const float> GetVerificationLogits() const noexcept {
    return h_verification_logits_;
  }
  [[nodiscard]] std::span<const float> CopyVerificationLogits(std::size_t row);

  /// Copies the logits produced by the most recent forward pass to host memory.
  [[nodiscard]] std::span<const float> CopyLastLogits();

  /// Whether one prompt chunk of `batch` rows takes the FP16 prefill route.
  [[nodiscard]] bool UsesFp16Prefill(std::size_t batch) const;

  /// Samples the most recent device-resident logit row and transfers one token.
  [[nodiscard]] tokenization::TokenId SampleLastLogits(
      sampling::SamplerState& sampler);

  /// Restores a saved frontier row and samples with the same GPU operations
  /// as a fresh autoregressive request.
  [[nodiscard]] tokenization::TokenId SampleCachedLogits(
      std::span<const float> logits, sampling::SamplerState& sampler);

  /// Samples one row from the most recent verification batch without copying
  /// its vocabulary-sized logits to the host.
  [[nodiscard]] tokenization::TokenId SampleVerificationLogits(
      std::size_t row, sampling::SamplerState& sampler);

  /// Performs one exact sampled-speculation accept/residual decision on the
  /// GPU, returning only the decision and selected token.
  [[nodiscard]] core::speculative::SampledVerificationResult VerifySampledToken(
      std::size_t row, tokenization::TokenId draft_token,
      std::span<const tokenization::TokenId> draft_candidate_ids,
      std::span<const float> draft_candidate_probabilities,
      double draft_token_probability, sampling::SamplerState& sampler);

  /// Captures into `pinned`, shared with the other slots' executors, instead
  /// of pages of its own. Call before ReservePromptHiddenCapture.
  void SharePromptHiddenPages(std::shared_ptr<PromptHiddenPinned> pinned) {
    h_prompt_hidden_.Share(std::move(pinned), arena_.stream);
  }
  /// Pins the prompt-capture bound for `layer_count` captured layers up front,
  /// so no request pays for the pinned allocation. A ledger is charged for
  /// the pinned bytes while the executor holds them.
  void ReservePromptHiddenCapture(std::size_t layer_count,
                                  cache::ResourceLedger* ledger = nullptr);
  [[nodiscard]] std::size_t PromptHiddenChargedBytes() const noexcept {
    return h_prompt_hidden_.ChargedBytes();
  }

  /// Enables host capture of every final-layer prompt hidden state. Disabled
  /// by default so ordinary prefill does not incur device-to-host copies.
  void SetPromptHiddenCapture(
      bool enabled, std::span<const std::uint32_t> target_layer_ids = {});

  /// Returns the flattened [prompt_tokens, hidden_size] capture from the most
  /// recent ForwardPromptBatch call.
  [[nodiscard]] std::span<const float> GetPromptHiddenStates() const noexcept {
    return h_prompt_hidden_.View();
  }

  /// Copies the final-layer hidden state from the most recent forward pass.
  [[nodiscard]] std::span<const float> CopyLastHidden();

  [[nodiscard]] std::uint32_t GetMaxPromptBatch() const noexcept {
    return arena_.GetMaxBatch();
  }
  [[nodiscard]] std::uint32_t GetMaxContext() const noexcept {
    return arena_.GetMaxContext();
  }
  [[nodiscard]] static QwenGpuMemoryUsage EstimateMemoryUsage(
      const models::qwen::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production(),
      bool shared_scratch = false, bool shared_kv = false,
      std::size_t verification_rows = std::numeric_limits<std::size_t>::max(),
      std::size_t capture_layers = 0);
  [[nodiscard]] QwenGpuMemoryUsage GetMemoryUsage() const;
  void SetCancellationCheck(std::function<bool()> check) {
    cancellation_check_ = std::move(check);
    vision_input_.SetCancellationCheck(cancellation_check_);
  }
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      std::uint32_t valid_context) const;
  void ConfigureVision(
      std::shared_ptr<const models::qwen::vision::Prompt> prompt,
      std::shared_ptr<models::qwen::vision::Encoder> encoder);
  [[nodiscard]] models::qwen::vision::DeviceInput& VisionInput() noexcept {
    return vision_input_;
  }
  [[nodiscard]] const models::qwen::vision::RopeLayout& VisionLayout()
      const noexcept {
    return vision_input_.layout();
  }
  [[nodiscard]] std::unique_ptr<QwenGpuSnapshot> SaveSnapshot(
      std::uint32_t valid_context);
  void RestoreSnapshot(const QwenGpuSnapshot& snapshot);
  void RestoreCompactSnapshot(std::span<const std::uint8_t> payload,
                              std::uint32_t expected_valid_context);

  /// Resets GPU state. Any reset failure is retained and rethrown by the next
  /// fallible operation; invalidation/cleanup itself remains noexcept.
  void Reset() noexcept;
  void SaveState(std::uint32_t valid_context);
  void RestoreState();
  /// Ends replay capture after the last verification chunk.
  void FinishVerification();

private:
  friend class models::qwen::ContinuationAdapter;
  models::qwen::ContinuationHooks* continuation_hooks_{nullptr};
  void CheckPrefillCancellation() const;
  void PrefillLayerCheckpoint(std::uint32_t layer);
  /// Leases the shared pass scratch for one prompt, verification or batched
  /// decode pass when the executor has one. On release the hidden rows later
  /// calls read (the pass's last row, or a batch's first rows) move back to
  /// the session's own set.
  class PassScratchLease {
  public:
    explicit PassScratchLease(QwenGpuExecutor& executor,
                              bool keep_hidden = true)
        : executor_(executor),
          leased_(executor.arena_.BeginPassScratch()),
          keep_hidden_(keep_hidden) {}
    ~PassScratchLease() {
      if (leased_) {
        if (keep_hidden_)
          executor_.ReturnPassScratch();
        else
          executor_.arena_.EndPassScratch();
      }
    }
    PassScratchLease(const PassScratchLease&) = delete;
    PassScratchLease& operator=(const PassScratchLease&) = delete;

  private:
    QwenGpuExecutor& executor_;
    bool leased_, keep_hidden_;
  };
  void ReturnPassScratch() noexcept;
  std::function<bool()> cancellation_check_;
  std::array<hipEvent_t, 2> prefill_events_{};
  void CheckReset() const {
    if (reset_failure_)
      std::rethrow_exception(reset_failure_);
    if (continuation_hooks_)
      continuation_hooks_->BeforeExecution();
  }
  std::exception_ptr reset_failure_;
  struct ReplayFrame;
  void BindReplayPlans(QwenPassPrograms& plans);
  void ReplaySsmState(std::uint32_t position, std::uint32_t count = 1);
  void EnsureVerificationLogits(std::size_t batch_size);
  [[nodiscard]] GpuSamplingParameters PrepareGpuSamplingParameters(
      const sampling::SamplerState& sampler);

  [[nodiscard]] tokenization::TokenId ForwardPromptChunk(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  [[nodiscard]] std::vector<tokenization::TokenId>
  ForwardDecodeEquivalentVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits);

  std::shared_ptr<const QwenGpuModel> model_;
  const models::QwenModelWeights& weights_;
  const tokenization::QwenTokenizer* tokenizer_;
  const QwenPassPrograms* programs_{};
  void BindPromptPlans(QwenPassPrograms&) const;
  void EmitDecodeRouteTelemetry() const;
  void BindDecodePlans(QwenPassPrograms&) const;
  void RunDecodePlan(unsigned pos, bool logits, QwenRecurrentStateIo state,
                     unsigned groups, bool split);
  const QwenExecutionPolicy policy_;
  struct BatchFrame;
  struct BatchLane {
    QwenGpuExecutor* executor;
    unsigned offset, size, position;
    KvarnPassPlan kvarn;
    float* split_k;
  };
  std::vector<BatchLane> batch_lanes_;
  void BindBatchPlans(QwenPassPrograms&) const;
  QwenGpuArena arena_;
  const detail::HipGraphCaptureKey graph_key_;
  detail::HipGraphDecodeExecutor graph_executor_;
  models::qwen::vision::DeviceInput vision_input_;
  std::vector<float> h_logits_;
  PromptHiddenBuffer h_prompt_hidden_;
  std::vector<float> h_verification_hidden_;
  std::vector<float> h_verification_logits_;
  std::vector<float> h_last_hidden_;
  float* d_verification_logits_{nullptr};
  std::size_t verification_logits_capacity_{0};
  std::size_t last_verification_rows_{0};
  std::size_t last_hidden_offset_{0};
  float* d_target_layer_features_{nullptr};
  GpuSamplingWorkspace sampling_workspace_;
  DeviceTokenSet han_tokens_;
  DeviceLogitBias logit_bias_;
  std::optional<tokenization::TokenId> next_token_;
  bool capture_prompt_hidden_{false};
  bool replaying_ssm_state_{false};
  std::shared_ptr<const models::qwen::AbliterationSettings> abliteration_;
  /// AbliterationDeviceWords floats, allocated when first turned ON and kept
  /// until destruction (a captured graph points at it).
  float* abliteration_device_{nullptr};
  /// LoRA (ConfigureLora): the selection, the matrices it adapts and its
  /// device words; the delta scratch of the session's passes and of its
  /// drafter's head, and the plain head rows. Allocated when first turned ON
  /// and kept until destruction (a captured graph points at them).
  std::shared_ptr<const adapt::SessionLoras> lora_;
  std::vector<QwenBoundLayer> term_selection_;
  std::unique_ptr<QwenTermScratch> term_workspace_, draft_term_workspace_;
  std::uint64_t lora_mask_identity_{0};
  QwenLoraWord* lora_words_{nullptr};
  float* lora_t_{nullptr};
  float* lora_t_draft_{nullptr};
  float* lora_plain_{nullptr};
  template<class Items, class End>
  static QwenTerms BatchTerms(const Items& items, End end, hipStream_t stream,
                              float** plain) {
    const auto active = std::ranges::find_if(
        items, [](const auto& item) { return bool(item.executor->lora_); });
    if (active == items.end())
      return {};
    const auto& owner = *active->executor;
    auto& scratch = *owner.term_workspace_;
    if (items.size() > scratch.spans.size())
      throw std::length_error("LoRA batch exceeds pass capacity");
    std::copy(owner.term_selection_.begin(), owner.term_selection_.end(),
              scratch.selected.begin());
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto& e = *items[i].executor;
      scratch.spans[i] = {end(i), e.lora_ ? e.lora_words_ : nullptr};
      if (e.lora_ && &e != &owner)
        for (std::size_t j = 0; j < scratch.selected.size(); ++j)
          for (std::size_t k = 0; k < scratch.selected[j].size(); ++k)
            if (!e.term_selection_[j][k]->empty())
              scratch.selected[j][k] = e.term_selection_[j][k];
    }
    *plain = owner.lora_plain_;
    return {owner.model_->LoraDevice(),
            &scratch,
            scratch.selected,
            std::span(scratch.spans).first(items.size()),
            owner.lora_t_,
            stream};
  }
  std::vector<float> observer_row_;
  ActivationObserver activation_observer_;
};

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_EXECUTOR_HPP_
