#ifndef GUFO_FAMILIES_QWEN_DFLASH_EXECUTOR_HPP_
#define GUFO_FAMILIES_QWEN_DFLASH_EXECUTOR_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/adapt/lora_registry.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/memory_usage.hpp"
#include "src/core/quant/exl3/reference.hpp"
#include "src/core/speculative/draft_provider.hpp"
#include "src/core/speculative/prompt_lookup.hpp"
#include "src/core/text/launch_plan.hpp"
#include "src/families/qwen/dflash/plan.hpp"
#include "src/families/qwen/dflash/weights.hpp"
#include "src/families/qwen/draft_costs.hpp"
#include "src/families/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/gemm/hipblaslt.hpp"
#include "src/kernels/rocm/sampling/sample.hpp"

namespace gufo::hip {

namespace kernels {
struct DFlashSampling;
}

/// Optional synchronous host observation for the independent reference test.
/// The span is valid only during the callback; production leaves it empty.
using DFlashTrace =
    std::function<void(std::string_view, std::span<const float>)>;

class QwenDFlashGpuExecutor;

struct QwenDFlashContextRequest {
  enum class Source { kHost, kSharedDevice };
  QwenDFlashGpuExecutor* executor{nullptr};
  std::span<const float> features;
  std::uint32_t position{0};
  DFlashTrace trace;
};

struct QwenDFlashBlockRequest {
  QwenDFlashGpuExecutor* executor{nullptr};
  tokenization::TokenId anchor{0};
  std::uint32_t position{0};
  std::uint32_t draft_count{0};
  float temperature{0.0F};
  std::span<const float> uniforms;
  DFlashTrace trace;
  const sampling::SamplerState* sampler{nullptr};
  std::vector<float>* confidences{};
  bool return_candidates{};
};

class QwenDFlashGpuSnapshot final {
public:
  ~QwenDFlashGpuSnapshot();

  QwenDFlashGpuSnapshot(const QwenDFlashGpuSnapshot&) = delete;
  QwenDFlashGpuSnapshot& operator=(const QwenDFlashGpuSnapshot&) = delete;
  QwenDFlashGpuSnapshot(QwenDFlashGpuSnapshot&&) = delete;
  QwenDFlashGpuSnapshot& operator=(QwenDFlashGpuSnapshot&&) = delete;

  [[nodiscard]] std::size_t PayloadBytes() const noexcept {
    return payload_bytes_;
  }
  [[nodiscard]] std::uint32_t ValidContext() const noexcept {
    return valid_context_;
  }
  [[nodiscard]] std::size_t PersistentPayloadBytes() const;
  [[nodiscard]] std::size_t SerializePersistent(
      std::span<std::uint8_t> destination) const;

private:
  QwenDFlashGpuSnapshot() = default;

  void* d_k_{nullptr};
  void* d_v_{nullptr};
  std::size_t elements_per_layer_{0};
  std::uint32_t num_layers_{0};
  std::uint32_t kv_width_{0};
  std::uint32_t max_context_{0};
  std::uint32_t valid_context_{0};
  std::uint32_t history_capacity_{0};
  std::size_t payload_bytes_{0};

  friend class QwenDFlashGpuExecutor;
};

/// What a DFlash-2 drafter reads from its target, independent of the target
/// model: the drafter has no embedding or LM head of its own. It embeds its
/// block through the target's token table and scores proposals with the
/// target's head (device tensors the target keeps alive), and the target
/// supplies the hidden states of its `target_layer_ids` (InjectTargetContext*).
struct DFlashTargetBinding {
  core::weights::TensorRef token_embedding;  ///< device [vocab][hidden]
  core::weights::TensorRef output;           ///< device head [vocab][hidden]
  /// Rotation signs a rotated head reads its input through, else null.
  const std::uint32_t* output_rotation = nullptr;
  std::uint32_t hidden_size{0};
  std::uint32_t vocab_size{0};
  std::uint32_t generation_vocab_size{0};
  std::uint32_t num_layers{0};
  /// Keeps the target's device tensors alive while the drafter exists.
  std::shared_ptr<const void> owner;
  const tokenization::QwenTokenizer* tokenizer{nullptr};
  /// Validated extended session capacity, zero for native positions only.
  std::uint32_t extended_context{};
};

/// Immutable GPU-visible DFlash / DFlash-2 model weights and topology.
class QwenDFlashGpuModel final {
public:
  ~QwenDFlashGpuModel();

  QwenDFlashGpuModel(const QwenDFlashGpuModel&) = delete;
  QwenDFlashGpuModel& operator=(const QwenDFlashGpuModel&) = delete;
  QwenDFlashGpuModel(QwenDFlashGpuModel&&) = delete;
  QwenDFlashGpuModel& operator=(QwenDFlashGpuModel&&) = delete;

  [[nodiscard]] static std::shared_ptr<const QwenDFlashGpuModel> Create(
      std::shared_ptr<const core::GgufReader> dflash_reader,
      DFlashTargetBinding target, std::string* error_msg = nullptr);

  /// A drafter of any target: `path` is a DFlash-2 GGUF file or a Hugging
  /// Face checkpoint (IsSafetensorsDraft).
  [[nodiscard]] static std::shared_ptr<const QwenDFlashGpuModel> Create(
      const std::string& path, DFlashTargetBinding target,
      std::string* error_msg = nullptr);

  [[nodiscard]] const speculative::QwenDFlashWeights& GetWeights()
      const noexcept {
    return weights_;
  }
  [[nodiscard]] const speculative::DFlashDecoderConfig& GetConfig()
      const noexcept {
    return weights_.config;
  }
  [[nodiscard]] const speculative::QwenDFlashConfig& GetDFlashConfig()
      const noexcept {
    return weights_.dflash_config;
  }
  [[nodiscard]] bool SupportsProposal(std::uint32_t requested) const noexcept {
    return requested && requested < GetDFlashConfig().block_size;
  }
  [[nodiscard]] bool SupportsContext(std::uint32_t requested) const noexcept {
    return requested && requested <= context_capacity_;
  }
  [[nodiscard]] std::uint32_t ProposalCapacity(std::uint32_t requested) const {
    if (!SupportsProposal(requested))
      throw std::invalid_argument(
          "DFlash draft count exceeds the loaded proposal block");
    return requested;
  }
  /// The token draft backend uses the target tokenizer for lookup boundaries.
  [[nodiscard]] const tokenization::QwenTokenizer& GetTokenizer() const {
    if (tokenizer_ == nullptr)
      throw std::logic_error("DFlash drafter has no Qwen target tokenizer");
    return *tokenizer_;
  }
  [[nodiscard]] std::size_t GetPackedWeightBytes() const noexcept {
    return packed_weight_bytes_;
  }

private:
  QwenDFlashGpuModel(std::shared_ptr<const core::GgufReader> dflash_reader,
                     speculative::QwenDFlashWeights weights,
                     std::vector<void*> allocations,
                     std::size_t packed_weight_bytes);
  [[nodiscard]] static std::shared_ptr<const QwenDFlashGpuModel> Build(
      std::shared_ptr<const core::GgufReader> dflash_reader,
      speculative::QwenDFlashWeights raw_weights,
      const DFlashTargetBinding& target, std::string* error_msg);

  std::shared_ptr<const core::GgufReader> dflash_reader_;
  std::shared_ptr<const void> target_owner_;
  const tokenization::QwenTokenizer* tokenizer_{nullptr};
  speculative::QwenDFlashWeights weights_;
  std::vector<void*> allocations_;
  std::size_t packed_weight_bytes_{0};
  std::uint32_t context_capacity_{};
};

class QwenDFlashGpuDraftBackend;

class DFlashContinuationHooks {
public:
  virtual void BeforeExecution() = 0;
  virtual void WriteFailed() noexcept = 0;

protected:
  ~DFlashContinuationHooks() = default;
};

/// Session executor for GPU DFlash / DFlash-2 parallel block drafting.
class QwenDFlashGpuExecutor final {
public:
  ~QwenDFlashGpuExecutor();

  QwenDFlashGpuExecutor(const QwenDFlashGpuExecutor&) = delete;
  QwenDFlashGpuExecutor& operator=(const QwenDFlashGpuExecutor&) = delete;
  QwenDFlashGpuExecutor(QwenDFlashGpuExecutor&&) = delete;
  QwenDFlashGpuExecutor& operator=(QwenDFlashGpuExecutor&&) = delete;

  /// `stream`: run on the caller's stream (a target that orders the drafter
  /// with its own passes) instead of a private one.
  [[nodiscard]] static std::unique_ptr<QwenDFlashGpuExecutor> Create(
      std::shared_ptr<const QwenDFlashGpuModel> model,
      std::uint32_t max_context = 4096, std::string* error_msg = nullptr,
      hipStream_t stream = nullptr);

  void Reset() noexcept;

  /// Ingests target multi-layer hidden states and injects K/V into the draft
  /// cache.
  bool InjectTargetContext(std::span<const float> target_features,
                           std::uint32_t position, std::uint32_t num_tokens,
                           const DFlashTrace& trace = {});

  /// Injects `num_tokens` feature rows already on the device (ordered on
  /// this executor's stream) at `position`. Only the rows a later block can
  /// attend (the final window) are projected. A position other than the
  /// injected length (rows skipped or rewound) starts the attended history
  /// at `position`: older cache rows may belong to another sequence.
  bool InjectTargetContextDevice(const float* features, std::uint32_t position,
                                 std::uint32_t num_tokens);

  /// Projects committed features together and writes each private cache at
  /// its original absolute positions. Reuses the coordinator's scalar scratch.
  /// Shared device features are ordered on one target stream. As with
  /// InjectTargetContextDevice, a gap starts a new attended history.
  static void InjectTargetContextBatch(
      std::span<const QwenDFlashContextRequest> requests,
      QwenDFlashContextRequest::Source source =
          QwenDFlashContextRequest::Source::kHost);

  /// Executes non-causal parallel block diffusion drafting.
  [[nodiscard]] std::vector<tokenization::TokenId> ForwardBlock(
      tokenization::TokenId anchor_token, std::uint32_t current_pos,
      std::uint32_t draft_count, float temperature = 0.0F,
      std::span<const float> sample_uniforms = {},
      std::vector<float>* out_confidences = nullptr,
      std::vector<tokenization::TokenId>* out_candidate_ids = nullptr,
      std::vector<float>* out_candidate_probabilities = nullptr,
      const DFlashTrace& trace = {},
      const sampling::SamplerState* sampler = nullptr);

  /// Shared projections with independent attention, convolution and selector
  /// boundaries. A single request retains the ordinary block execution.
  [[nodiscard]] static std::vector<core::speculative::DraftProposal>
  ForwardBlockBatch(std::span<const QwenDFlashBlockRequest> requests);

  [[nodiscard]] std::unique_ptr<QwenDFlashGpuSnapshot> SaveSnapshot() const;
  void RestoreSnapshot(const QwenDFlashGpuSnapshot& snapshot);
  void RestorePersistentSnapshot(std::span<const std::uint8_t> payload);
  [[nodiscard]] std::size_t StateBytes() const noexcept;
  [[nodiscard]] std::size_t SnapshotPayloadBytes() const noexcept;
  [[nodiscard]] MemoryUsage GetMemoryUsage() const noexcept;
  [[nodiscard]] static MemoryUsage EstimateMemoryUsage(
      const QwenDFlashGpuModel& model, std::uint32_t max_context,
      std::size_t max_batch_width = 1, std::uint32_t draft_tokens = UINT32_MAX);

  [[nodiscard]] std::size_t GetHiddenSize() const noexcept {
    return model_->GetConfig().hidden_size;
  }
  [[nodiscard]] std::size_t GetTargetFeaturesSize() const noexcept {
    return model_->GetDFlashConfig().target_layer_ids.size() * GetHiddenSize();
  }
  [[nodiscard]] std::uint32_t GetInjectedContextLength() const noexcept {
    return injected_context_len_;
  }
  /// First injected position blocks attend (InjectTargetContextDevice).
  [[nodiscard]] std::uint32_t GetHistoryFloor() const noexcept {
    return history_floor_;
  }
  [[nodiscard]] const QwenDFlashGpuModel& GetModel() const noexcept {
    return *model_;
  }

  /// A per-session delta of the target head the drafter scores with (the
  /// session's LoRA head delta): called after the head projection, on this
  /// executor's stream, with the head's plain input rows x ([rows][hidden])
  /// and the logits ([rows][vocab]) it adds to. It enqueues only and throws
  /// on failure. A rotated head still passes the unrotated rows. Empty: none.
  /// `active` says whether the delta currently launches anything; a block
  /// keeps the plain rows of a rotated head only then.
  using HeadDelta = std::function<void(const float* x, float* logits,
                                       std::uint32_t rows, hipStream_t stream)>;
  void SetHeadDelta(HeadDelta delta, std::function<bool()> active) {
    head_delta_ = std::move(delta);
    head_active_ = std::move(active);
  }

private:
  struct ProposalPass;
  std::vector<core::plan::BoundLaunch> proposal_plan_;
  static void TraceTensor(const DFlashTrace&, std::string_view, const float*,
                          std::size_t, hipStream_t);
  void BindProposalPlan();
  static void NormalizeAndRotateQK(
      float* query, float* key, const float* query_weight,
      const float* key_weight, const speculative::DFlashDecoderConfig& config,
      std::uint32_t query_heads, std::size_t rows, std::uint32_t position,
      hipStream_t stream);
  HeadDelta head_delta_;
  std::function<bool()> head_active_;
  [[nodiscard]] bool HeadDeltaActive() const {
    return head_delta_ && (!head_active_ || head_active_());
  }
  /// head_delta_ over `rows` head rows (see SetHeadDelta).
  void AddHeadDelta(const float* x, float* logits, std::size_t rows,
                    hipStream_t stream) const;
  [[nodiscard]] kernels::DFlashSampling PrepareDraftSampling(
      const sampling::SamplerState* sampler, hipStream_t stream);
  QwenDFlashGpuExecutor(std::shared_ptr<const QwenDFlashGpuModel> model,
                        std::uint32_t max_context, hipStream_t stream);
  friend class QwenDFlashGpuDraftBackend;
  void CheckContinuation() const {
    if (continuation_hooks_)
      continuation_hooks_->BeforeExecution();
  }
  DFlashContinuationHooks* continuation_hooks_{nullptr};

  bool InjectTargetContextChunk(std::span<const float> target_features,
                                std::uint32_t position,
                                std::uint32_t num_tokens,
                                const DFlashTrace& trace);
  /// The chunk above once its rows are in d_target_features_ or `features`.
  struct ContextRows {
    QwenDFlashGpuExecutor& executor;
    unsigned position, count;
    std::size_t first;
    const DFlashTrace& trace;
  };
  void ProjectTargetContext(const float* features, std::size_t rows,
                            std::span<const ContextRows> lanes);

  void Allocate();
  void Free() noexcept;
  [[nodiscard]] static std::size_t BatchScratchBytes(
      const QwenDFlashGpuModel& model, std::size_t rows);
  void PrepareBlockGemms();
  void RunBlockGemm(const core::weights::TensorRef& weight, const float* input,
                    float* output, std::size_t batch_size,
                    std::size_t output_size, std::size_t input_size,
                    bool packed = false);
  void RunInjectGemm(const core::weights::TensorRef& weight, const float* input,
                     float* output, std::size_t num_tokens,
                     std::size_t output_size, std::size_t input_size);

  std::shared_ptr<const QwenDFlashGpuModel> model_;
  std::uint32_t max_context_{4096};
  std::uint32_t injected_context_len_{0};
  std::uint32_t history_floor_{0};
  std::uint32_t history_capacity_{0};
  std::uint32_t injection_capacity_{0};
  hipStream_t stream_{nullptr};
  bool owns_stream_{true};
  std::unique_ptr<HipblasLtGemm> hipblaslt_gemm_;

  // GPU Allocations for draft KV cache
  std::vector<float*> d_injected_k_;
  std::vector<float*> d_injected_v_;

  // GPU Scratch buffers
  float* d_target_features_{nullptr};
  DeviceTokenSet han_tokens_;
  DeviceLogitBias logit_bias_;
  float* d_fused_features_{nullptr};
  float* d_block_hidden_{nullptr};
  float* d_block_normed_{nullptr};
  float* d_conv_hidden_{nullptr};
  float* d_dynamic_coefficients_{nullptr};
  float* d_q_{nullptr};
  float* d_k_block_{nullptr};
  float* d_v_block_{nullptr};
  float* d_attn_out_{nullptr};
  float* d_ffn_gate_{nullptr};
  float* d_ffn_up_{nullptr};
  float* d_ffn_down_{nullptr};
  float* d_logits_{nullptr};
  float* d_selector_hidden_{nullptr};
  std::uint32_t* d_selector_candidate_ids_{nullptr};
  float* d_selector_candidate_probabilities_{nullptr};
  float* d_selector_uniforms_{nullptr};
  float* d_confidences_{nullptr};
  std::uint32_t* d_out_token_{nullptr};
  hip_bfloat16* d_bf16_input_{nullptr};
  // Workspace of the target's EXL3 output head (reference path, and the X2b
  // fast path for up to 64 rows); null pointers when the head is not EXL3.
  std::unique_ptr<quant::exl3::ProjectionWorkspace> exl3_scratch_;
  std::size_t scratch_bytes_{0};
  void* d_batch_scratch_{nullptr};
  std::size_t batch_scratch_bytes_{0};
};

struct QwenDFlashGpuDraftConfig {
  std::uint32_t max_context{4096};
  std::uint32_t max_draft_tokens{core::speculative::kDefaultDraftTokens};
  core::speculative::WidthMode policy{core::speculative::WidthMode::kAdaptive};
};

/// Serialized draft-slot metadata. Preserve field order for existing caches.
struct DFlashContinuationMetadata {
  std::uint32_t version{2}, injected{}, pending_rows{}, primed{};
  float controller{};
  std::uint32_t last_full_width{};
  speculative::PromptLookup<tokenization::TokenId>::State lookup;
};

/// Adapts the GPU DFlash executor to the shared speculative interface.
class QwenDFlashGpuDraftBackend final
    : public models::qwen::DFlashDraftProvider<QwenDFlashGpuDraftBackend> {
  friend class models::qwen::DFlashDraftProvider<QwenDFlashGpuDraftBackend>;

public:
  ~QwenDFlashGpuDraftBackend() override = default;

  [[nodiscard]] static std::unique_ptr<QwenDFlashGpuDraftBackend> Create(
      std::shared_ptr<const QwenDFlashGpuModel> model,
      QwenDFlashGpuDraftConfig config = {}, std::string* error_msg = nullptr);

  [[nodiscard]] static std::unique_ptr<QwenDFlashGpuDraftBackend>
  CreateFromGguf(std::string_view dflash_model_path, DFlashTargetBinding target,
                 QwenDFlashGpuDraftConfig config = {},
                 std::string* error_msg = nullptr);

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "QwenDFlashGpuDraftBackend";
  }

  void SetHeadDelta(QwenDFlashGpuExecutor::HeadDelta delta,
                    std::function<bool()> active) {
    executor_->SetHeadDelta(std::move(delta), std::move(active));
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  [[nodiscard]] std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept override {
    return executor_->GetModel().GetDFlashConfig().target_layer_ids;
  }

  [[nodiscard]] bool PrimeTargetContext(
      const core::speculative::DraftTargetContext& context) override;
  [[nodiscard]] bool AppendTargetContext(
      const core::speculative::DraftTargetContext& context,
      std::uint32_t position) override;

  void UpdateTargetHidden(std::span<const float> hidden) override;

  [[nodiscard]] bool SupportsSampledProposals() const noexcept override {
    return true;
  }
  [[nodiscard]] std::vector<core::speculative::DraftProposal> ProposeBatch(
      std::span<const core::speculative::DraftProposalRequest> requests)
      override;

  void AcceptFeedback(std::span<const tokenization::TokenId> accepted,
                      tokenization::TokenId correction_token) override;

  [[nodiscard]] std::size_t SnapshotPayloadBytes() const override;
  [[nodiscard]] std::unique_ptr<core::speculative::DraftSnapshot> Snapshot()
      const override;
  void RestoreSnapshot(
      const core::speculative::DraftSnapshot& snapshot) override;
  void RestorePersistentSnapshot(
      std::span<const std::uint8_t> payload) override;

  void Reset() noexcept override;
  void BeginRequest() noexcept override {
    try {
      CheckContinuation();
      controller_.Reset();
      lookup_.BeginRequest();
    } catch (...) {
      if (continuation_hooks_)
        continuation_hooks_->WriteFailed();
    }
  }
  /// The most recent verification has not yet injected these target rows.
  /// Discard them when the target returns to its saved verification frontier.
  void DiscardPendingTargetContext(std::uint32_t position);

  void SetContinuationHooks(DFlashContinuationHooks* hooks) noexcept {
    executor_->continuation_hooks_ = hooks;
    continuation_hooks_ = hooks;
  }
  [[nodiscard]] hipStream_t Stream() const noexcept {
    return executor_->stream_;
  }
  [[nodiscard]] bool ProposalActive() const noexcept {
    return proposal_active_;
  }
  [[nodiscard]] const std::vector<float>& PendingFeatures() const noexcept {
    return pending_target_features_;
  }
  [[nodiscard]] float* HistoryPlane(std::size_t layer,
                                    bool key) const noexcept {
    return key ? executor_->d_injected_k_[layer]
               : executor_->d_injected_v_[layer];
  }
  [[nodiscard]] std::size_t ValidHistoryBytes(
      std::size_t plane_bytes) const noexcept {
    const auto capacity = executor_->history_capacity_;
    return plane_bytes / capacity *
           std::min(executor_->injected_context_len_, capacity);
  }
  [[nodiscard]] DFlashContinuationMetadata CaptureContinuation(
      std::uint32_t position) const;
  [[nodiscard]] bool ValidateContinuation(DFlashContinuationMetadata& metadata,
                                          std::uint32_t position) const;
  void RestoreContinuation(const DFlashContinuationMetadata& metadata,
                           std::span<const std::byte> features);

  [[nodiscard]] MemoryUsage GetMemoryUsage() const noexcept {
    return executor_->GetMemoryUsage();
  }
  [[nodiscard]] std::uint32_t GetInjectedContextLength() const noexcept {
    return executor_->GetInjectedContextLength();
  }

private:
  void InjectPendingFeatures(std::uint32_t position);
  void CheckContinuation() const {
    if (continuation_hooks_)
      continuation_hooks_->BeforeExecution();
  }
  DFlashContinuationHooks* continuation_hooks_{nullptr};
  [[nodiscard]] std::uint32_t PendingFeatureCount(std::uint32_t position) const;
  QwenDFlashGpuDraftBackend(std::unique_ptr<QwenDFlashGpuExecutor> executor,
                            QwenDFlashGpuDraftConfig config);
  void PrepareProposal(const core::speculative::DraftProposalRequest&);
  void ReadProposal(const core::speculative::DraftProposalRequest&, unsigned,
                    std::span<const float>, core::speculative::DraftProposal&);

  [[nodiscard]] std::optional<core::speculative::DraftProposal> TryLookup(
      std::span<const tokenization::TokenId> tokens, std::uint32_t position,
      std::uint32_t limit, bool sampled);

  std::unique_ptr<QwenDFlashGpuExecutor> executor_;
  QwenDFlashGpuDraftConfig config_;
  speculative::BlockAcceptance controller_;
  std::array<tokenization::TokenId, 3> lookup_boundaries_{};
  speculative::PromptLookup<tokenization::TokenId> lookup_;
  std::size_t lookup_start_{0};
  bool lookup_proposal_{false};
  std::vector<float> pending_target_features_;
  std::vector<tokenization::TokenId> proposed_tokens_;
  bool primed_{false};
  bool proposal_active_{false};
};

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_FAMILIES_QWEN_DFLASH_EXECUTOR_HPP_
