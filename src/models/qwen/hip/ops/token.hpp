#ifndef GUFO_MODELS_QWEN_HIP_OPS_TOKEN_HPP_
#define GUFO_MODELS_QWEN_HIP_OPS_TOKEN_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen/vision/rope.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::hip {

inline constexpr std::uint32_t kInvalidSampleToken = UINT32_MAX;

inline std::uint32_t CheckedSampleToken(std::uint32_t token,
                                        std::size_t vocab_size) {
  if (token >= vocab_size)
    throw std::runtime_error("logit distribution contains no finite values");
  return token;
}

struct GpuSamplingWorkspace {
  float* adjusted_logits{nullptr};
  float* sorted_logits{nullptr};
  std::uint32_t* token_ids{nullptr};
  std::uint32_t* sorted_token_ids{nullptr};
  sampling::TokenPenalty* penalties{nullptr};
  std::uint32_t* draft_candidate_ids{nullptr};
  float* draft_candidate_probabilities{nullptr};
  std::uint32_t* speculative_accepted{nullptr};
  void* sort_temp_storage{nullptr};
  std::size_t sort_temp_storage_bytes{0};
  std::size_t vocab_size{0};
  std::size_t penalty_capacity{0};

  [[nodiscard]] std::size_t SizeBytes() const noexcept {
    if (vocab_size == 0)
      return 0;
    return 2 * vocab_size * (sizeof(float) + sizeof(std::uint32_t)) +
           penalty_capacity * (sizeof(sampling::TokenPenalty) +
                               sizeof(std::uint32_t) + sizeof(float)) +
           sizeof(std::uint32_t) + sort_temp_storage_bytes;
  }
};

struct GpuSamplingParameters {
  float temperature{0.0F};
  std::int32_t top_k{0};
  float top_p{1.0F};
  float min_p{0.0F};
  std::size_t min_keep{0};
  float repeat_penalty{1.0F};
  float frequency_penalty{0.0F};
  float presence_penalty{0.0F};
  double uniform{0.0};
  /// SamplerState::han_bias (the offset at the sampled position) added to
  /// every token of the device set han_tokens after the penalties; zero (or
  /// a null set) skips it.
  const std::uint32_t* han_tokens{nullptr};
  float han_bias{0.0F};
  /// The device row of SamplerState::logit_bias (the sampled position's
  /// phase), added after the Han offset; null skips it.
  const float* logit_bias{nullptr};
};

/// A device copy of a host TokenSet (same bit layout). Get uploads a set on
/// first use and returns the retained copy while the same set is supplied.
/// The copy covers `vocab_size` tokens, zero-padded when the host set (built
/// from the tokenizer) is shorter than the logit rows, so kernels index it
/// without bounds checks. The upload synchronizes `stream`; never call it
/// during graph capture.
class DeviceTokenSet {
public:
  DeviceTokenSet() = default;
  ~DeviceTokenSet();
  DeviceTokenSet(const DeviceTokenSet&) = delete;
  DeviceTokenSet& operator=(const DeviceTokenSet&) = delete;

  [[nodiscard]] const std::uint32_t* Get(
      const std::shared_ptr<const sampling::TokenSet>& set,
      std::size_t vocab_size, hipStream_t stream);

private:
  std::shared_ptr<const sampling::TokenSet> source_;
  std::uint32_t* words_{nullptr};
  std::size_t vocab_size_{0};
};

/// A device copy of a host LogitBias: one row of `vocab_size` floats per
/// phase (one shared row when both phases share their host array),
/// zero-padded or truncated to the logit rows so kernels index it without
/// bounds checks. Get uploads a combination on first use and returns the
/// retained rows while the same one is supplied; the catalog hands equal
/// selections the same object. A new combination overwrites the retained
/// buffers (no reallocation). The upload synchronizes `stream`; never call
/// it during graph capture.
class DeviceLogitBias {
public:
  struct Rows {
    const float* reasoning{nullptr};
    const float* answer{nullptr};
  };

  DeviceLogitBias() = default;
  ~DeviceLogitBias();
  DeviceLogitBias(const DeviceLogitBias&) = delete;
  DeviceLogitBias& operator=(const DeviceLogitBias&) = delete;

  [[nodiscard]] Rows Get(const std::shared_ptr<const sampling::LogitBias>& bias,
                         std::size_t vocab_size, hipStream_t stream);
  /// The device row of `phase`, one of the host arrays of `bias` (as
  /// SamplerState::logit_bias returns it); null for a null phase.
  [[nodiscard]] const float* Row(
      const std::shared_ptr<const sampling::LogitBias>& bias,
      const std::vector<float>* phase, std::size_t vocab_size,
      hipStream_t stream);
  /// The row of the sampler's next position.
  [[nodiscard]] const float* Row(const sampling::SamplerState& sampler,
                                 std::size_t vocab_size, hipStream_t stream) {
    return Row(sampler.config().logit_bias, sampler.logit_bias(), vocab_size,
               stream);
  }

private:
  void Release() noexcept;
  std::shared_ptr<const sampling::LogitBias> source_;
  float* reasoning_buffer_{nullptr};
  float* answer_buffer_{nullptr};
  /// The rows of source_: buffers, the reasoning buffer for both phases
  /// when they share one array, or null for a null phase.
  const float* reasoning_{nullptr};
  const float* answer_{nullptr};
  std::size_t vocab_size_{0};
  std::vector<float> staging_;
};

/// Adds bias[t] to logits[t] for every token of one row of `vocab_size`
/// logits.
void LaunchDenseLogitBias(float* logits, const float* bias,
                          std::size_t vocab_size, hipStream_t stream = nullptr);

/// Adds `bias` to logits[t] of every token t in the device set `tokens`
/// (one row of `vocab_size` logits).
void LaunchTokenSetBias(float* logits, const std::uint32_t* tokens, float bias,
                        std::size_t vocab_size, hipStream_t stream = nullptr);

void AllocateGpuSamplingWorkspace(GpuSamplingWorkspace* workspace,
                                  std::size_t vocab_size,
                                  std::size_t penalty_capacity);
[[nodiscard]] std::size_t EstimateGpuSamplingWorkspaceBytes(
    std::size_t vocab_size, std::size_t penalty_capacity);
void FreeGpuSamplingWorkspace(GpuSamplingWorkspace* workspace) noexcept;

/// Sorts finite logits into workspace.sorted_logits/sorted_token_ids.
/// A nonzero keep requests only that exact prefix; other entries are undefined.
/// Equal logits retain ascending token IDs. Non-finite values sort last.
void LaunchGPUSortLogits(const float* logits, GpuSamplingWorkspace* workspace,
                         hipStream_t stream = nullptr, std::size_t keep = 0);

/// Samples one device-resident logit row and writes a single device token.
///
/// No finite target value yields kInvalidSampleToken; the host must reject it.
/// Penalties are host-resident unique-token records from SamplerState.
void LaunchGPUSampling(const float* logits, std::uint32_t* out_token,
                       std::size_t vocab_size,
                       const GpuSamplingParameters& parameters,
                       const sampling::TokenPenalty* penalties,
                       std::size_t penalty_count,
                       GpuSamplingWorkspace* workspace,
                       hipStream_t stream = nullptr);

/// Applies the target sampling policy to one device-resident verification row,
/// accepts `draft_token` with the lossless speculative ratio, or samples the
/// residual target-minus-draft distribution after rejection.
///
/// Invalid targets yield kInvalidSampleToken and out_accepted = 2.
/// Draft candidate spans and penalty spans are host-resident compact arrays.
void LaunchGPUSpeculativeSampling(
    const float* logits, std::uint32_t* out_token, std::uint32_t* out_accepted,
    std::size_t vocab_size, const GpuSamplingParameters& parameters,
    std::uint32_t draft_token, float draft_token_probability,
    const std::uint32_t* draft_candidate_ids,
    const float* draft_candidate_probabilities,
    std::size_t draft_candidate_count, double acceptance_uniform,
    double residual_uniform, const sampling::TokenPenalty* penalties,
    std::size_t penalty_count, GpuSamplingWorkspace* workspace,
    hipStream_t stream = nullptr);

/// Asynchronously copies embedding row for token_id into out_hidden
void LaunchEmbeddingLookup(const void* table, core::GgmlType type,
                           std::uint32_t token_id, float* out_hidden,
                           std::size_t hidden_size,
                           hipStream_t stream = nullptr);

/// Asynchronously copies embedding row for *d_token_id into out_hidden
void LaunchEmbeddingLookup(const void* table, core::GgmlType type,
                           const std::uint32_t* d_token_id, float* out_hidden,
                           std::size_t hidden_size,
                           hipStream_t stream = nullptr);

/// De-interleaves [Q0 (head_dim), Gate0 (head_dim), Q1, Gate1, ...] into
/// separate Q and Gate buffers
void LaunchUnpackQG(const float* qg_interleaved, float* q_out, float* gate_out,
                    std::uint32_t num_heads, std::uint32_t head_dim,
                    hipStream_t stream = nullptr);

/// Computes Rotary Position Embedding (RoPE) on Q and K heads
void LaunchRoPE(float* q, float* k, std::uint32_t num_heads,
                std::uint32_t num_kv_heads, std::uint32_t head_dim,
                std::uint32_t rotary_dim, std::uint32_t pos, float rope_theta,
                hipStream_t stream = nullptr,
                const models::qwen::vision::DeviceRope* rope = nullptr);

/// Computes Rotary Position Embedding (RoPE) reading position from device
/// memory
void LaunchRoPE(float* q, float* k, std::uint32_t num_heads,
                std::uint32_t num_kv_heads, std::uint32_t head_dim,
                std::uint32_t rotary_dim, const std::uint32_t* d_pos,
                float rope_theta, hipStream_t stream = nullptr,
                const models::qwen::vision::DeviceRope* rope = nullptr);

/// Computes parallel GPU argmax reduction over logits
void LaunchGPUArgmax(const float* logits, std::uint32_t* out_token,
                     std::size_t vocab_size, hipStream_t stream = nullptr);

/// Resolves batched argmax kernels without running them or touching model
/// state.
hipError_t PrepareBatchedGPUArgmax();

/// Reduce the valid prefix of each logit row. A zero stride means vocab_size.
void LaunchBatchedGPUArgmax(const float* logits, std::uint32_t* out_tokens,
                            std::size_t batch_size, std::size_t vocab_size,
                            std::span<float> scratch,
                            hipStream_t stream = nullptr,
                            std::size_t row_stride = 0);

/// Batched Embedding lookup for B tokens
void LaunchBatchedEmbeddingLookup(const void* table, core::GgmlType type,
                                  const std::uint32_t* token_ids,
                                  float* out_hidden, std::size_t batch_size,
                                  std::size_t hidden_size,
                                  hipStream_t stream = nullptr);

/// Batched Unpack Q and Gate across B tokens
void LaunchBatchedUnpackQG(const float* qg_interleaved, float* q_out,
                           float* gate_out, std::size_t batch_size,
                           std::uint32_t num_heads, std::uint32_t head_dim,
                           hipStream_t stream = nullptr);

/// Batched RoPE across B tokens starting at pos
void LaunchBatchedRoPE(float* q, float* k, std::size_t batch_size,
                       std::uint32_t num_heads, std::uint32_t num_kv_heads,
                       std::uint32_t head_dim, std::uint32_t rotary_dim,
                       std::uint32_t start_pos, float rope_theta,
                       hipStream_t stream = nullptr,
                       const models::qwen::vision::DeviceRope* rope = nullptr);

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_OPS_TOKEN_HPP_
