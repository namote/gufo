#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"

namespace gufo::hip::kernels {

// The DFlash-2 draft head is the target LM head, which the Q8 target keeps in
// BF16 at 2.54 GB -- half of everything the draft graph reads. Drafting is
// purely weight-bandwidth bound, and the draft only steers which tokens the
// target verifies, so a draft-private Q8_0 copy cannot change an emitted token:
// the verifier still runs the target's BF16 head.
void LaunchDFlashQuantizeBf16ToQ8_0(const void* bf16_source,
                                    void* q8_destination,
                                    std::size_t total_elements,
                                    hipStream_t stream) {
  if (bf16_source == nullptr || q8_destination == nullptr ||
      total_elements % kQ8_0BlockSize != 0) {
    return;
  }
  w8a8::QuantizeTiled<w8a8::Layout::kWeight>(
      static_cast<const hip_bfloat16*>(bf16_source), q8_destination, nullptr,
      total_elements / kQ8_0BlockSize, kQ8_0BlockSize, stream);
}

__global__ void dflash_grouped_dynamic_conv_kernel(
    const float* __restrict__ input,
    const float* __restrict__ dynamic_coefficients,
    const float* __restrict__ base_kernel, float* __restrict__ output,
    uint32_t num_tokens, uint32_t hidden_size, uint32_t kernel_size,
    uint32_t group_size, uint32_t side) {
  const uint64_t index =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t total = static_cast<uint64_t>(num_tokens) * hidden_size;
  if (index >= total) {
    return;
  }

  const uint32_t token = index / hidden_size;
  const uint32_t channel = index % hidden_size;
  const uint32_t groups = hidden_size / group_size;
  const uint32_t group = channel / group_size;
  const uint32_t coefficients_per_token = 2U * kernel_size * groups;

  float sum = 0.0F;
  for (uint32_t tap = 0; tap < kernel_size; ++tap) {
    if (token < tap) {
      continue;
    }
    const uint64_t dynamic_index =
        static_cast<uint64_t>(token) * coefficients_per_token +
        (side * kernel_size + tap) * groups + group;
    const uint64_t base_index =
        static_cast<uint64_t>(side * kernel_size + tap) * hidden_size + channel;
    const uint64_t input_index =
        static_cast<uint64_t>(token - tap) * hidden_size + channel;
    sum += (base_kernel[base_index] + dynamic_coefficients[dynamic_index]) *
           input[input_index];
  }
  output[index] = sum;
}

__global__ void dflash_silu_mul_kernel(float* __restrict__ gate,
                                       const float* __restrict__ up,
                                       uint32_t total_elements) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elements)
    return;

  const float g = gate[idx];
  const float silu_g = g / (1.0F + expf(-g));
  gate[idx] = silu_g * up[idx];
}

// Coalesced QK loads and shared K/V reads for adjacent query heads. Each
// head retains its original dot-product and 256-thread softmax reduction.
constexpr uint32_t kSelectorThreads = 128;
constexpr uint32_t kMaxSelectorTopK = 16;
constexpr uint32_t kSelectorTokensPerBlock = 2048;
/// Threads that cooperate on one candidate's low-rank transition score.
constexpr uint32_t kSelectorTransitionLanes =
    kSelectorThreads / kMaxSelectorTopK;

__device__ __forceinline__ void InsertSelectorCandidate(
    float score, uint32_t id, float* scores, uint32_t* ids,
    uint32_t selector_top_k) {
  if (score <= scores[selector_top_k - 1U]) {
    return;
  }
  uint32_t insertion = selector_top_k - 1U;
  while (insertion > 0U && score > scores[insertion - 1U]) {
    scores[insertion] = scores[insertion - 1U];
    ids[insertion] = ids[insertion - 1U];
    --insertion;
  }
  scores[insertion] = score;
  ids[insertion] = id;
}

/// Tree-merges the per-thread descending top-k lists held in shared memory into
/// slot zero. The previous implementation had thread zero fold all
/// kSelectorThreads lists serially, which dominated both selector kernels; a
/// pairwise merge does the same work in log2(threads) rounds. Ties keep the
/// lower slot, which is the same preference the serial fold had.
__device__ void MergeSelectorLists(float* scores, uint32_t* ids,
                                   uint32_t selector_top_k) {
  for (uint32_t stride = kSelectorThreads / 2U; stride > 0U; stride >>= 1U) {
    __syncthreads();
    if (threadIdx.x < stride) {
      float* mine_scores = scores + (threadIdx.x * kMaxSelectorTopK);
      uint32_t* mine_ids = ids + (threadIdx.x * kMaxSelectorTopK);
      const float* other_scores =
          scores + ((threadIdx.x + stride) * kMaxSelectorTopK);
      const uint32_t* other_ids =
          ids + ((threadIdx.x + stride) * kMaxSelectorTopK);
      float merged_scores[kMaxSelectorTopK];
      uint32_t merged_ids[kMaxSelectorTopK];
      uint32_t mine = 0;
      uint32_t other = 0;
      for (uint32_t index = 0; index < selector_top_k; ++index) {
        const bool take_mine =
            other >= selector_top_k ||
            (mine < selector_top_k && mine_scores[mine] >= other_scores[other]);
        if (take_mine) {
          merged_scores[index] = mine_scores[mine];
          merged_ids[index] = mine_ids[mine];
          ++mine;
        } else {
          merged_scores[index] = other_scores[other];
          merged_ids[index] = other_ids[other];
          ++other;
        }
      }
      for (uint32_t index = 0; index < selector_top_k; ++index) {
        mine_scores[index] = merged_scores[index];
        mine_ids[index] = merged_ids[index];
      }
    }
  }
  __syncthreads();
}

__global__ void dflash_selector_partial_topk_kernel(
    const float* __restrict__ logits, float* __restrict__ partial_scores,
    uint32_t* __restrict__ partial_ids, uint32_t vocab_size,
    uint32_t selector_top_k, uint32_t row_stride) {
  logits += uint64_t(blockIdx.y) * row_stride;
  partial_scores += uint64_t(blockIdx.y) * gridDim.x * selector_top_k;
  partial_ids += uint64_t(blockIdx.y) * gridDim.x * selector_top_k;
  __shared__ float shared_scores[kSelectorThreads * kMaxSelectorTopK];
  __shared__ uint32_t shared_ids[kSelectorThreads * kMaxSelectorTopK];

  float local_scores[kMaxSelectorTopK];
  uint32_t local_ids[kMaxSelectorTopK];
#pragma unroll
  for (uint32_t index = 0; index < kMaxSelectorTopK; ++index) {
    local_scores[index] = -INFINITY;
    local_ids[index] = 0;
  }

  const uint32_t begin = blockIdx.x * kSelectorTokensPerBlock;
  const uint32_t requested_end = begin + kSelectorTokensPerBlock;
  const uint32_t end = requested_end < vocab_size ? requested_end : vocab_size;
  for (uint32_t token = begin + threadIdx.x; token < end; token += blockDim.x) {
    InsertSelectorCandidate(logits[token], token, local_scores, local_ids,
                            selector_top_k);
  }

  const uint32_t shared_offset = threadIdx.x * kMaxSelectorTopK;
#pragma unroll
  for (uint32_t index = 0; index < kMaxSelectorTopK; ++index) {
    shared_scores[shared_offset + index] = local_scores[index];
    shared_ids[shared_offset + index] = local_ids[index];
  }

  MergeSelectorLists(shared_scores, shared_ids, selector_top_k);

  const uint32_t output_offset = blockIdx.x * selector_top_k;
  for (uint32_t index = threadIdx.x; index < selector_top_k;
       index += blockDim.x) {
    partial_scores[output_offset + index] = shared_scores[index];
    partial_ids[output_offset + index] = shared_ids[index];
  }
}

__device__ __forceinline__ void FinalizeSelector(
    const float* __restrict__ partial_scores,
    const uint32_t* __restrict__ partial_ids,
    const float* __restrict__ projected_hidden,
    const hip_bfloat16* __restrict__ predecessor_codebook,
    const hip_bfloat16* __restrict__ successor_codebook,
    const uint32_t* __restrict__ predecessor_token, uint32_t* output_token,
    float* __restrict__ output_confidence, float temperature,
    const float* __restrict__ sample_uniform,
    uint32_t* __restrict__ candidate_ids,
    float* __restrict__ candidate_probabilities, uint32_t partial_count,
    uint32_t selector_rank, uint32_t selector_top_k,
    DFlashSampling sampling = {},
    // Earlier iterations of this kernel write this history. Reload it for
    // each conditional q; cached read-only loads break sampled replay.
    const volatile uint32_t* previous_tokens = nullptr,
    uint32_t previous_count = 0) {
  __shared__ float shared_scores[kSelectorThreads * kMaxSelectorTopK];
  __shared__ uint32_t shared_ids[kSelectorThreads * kMaxSelectorTopK];
  __shared__ float
      shared_transition[kMaxSelectorTopK * kSelectorTransitionLanes];

  float local_scores[kMaxSelectorTopK];
  uint32_t local_ids[kMaxSelectorTopK];
#pragma unroll
  for (uint32_t index = 0; index < kMaxSelectorTopK; ++index) {
    local_scores[index] = -INFINITY;
    local_ids[index] = 0;
  }
  const uint32_t candidate_count = partial_count * selector_top_k;
  for (uint32_t index = threadIdx.x; index < candidate_count;
       index += blockDim.x) {
    InsertSelectorCandidate(partial_scores[index], partial_ids[index],
                            local_scores, local_ids, selector_top_k);
  }

  const uint32_t shared_offset = threadIdx.x * kMaxSelectorTopK;
#pragma unroll
  for (uint32_t index = 0; index < kMaxSelectorTopK; ++index) {
    shared_scores[shared_offset + index] = local_scores[index];
    shared_ids[shared_offset + index] = local_ids[index];
  }

  MergeSelectorLists(shared_scores, shared_ids, selector_top_k);

  const uint32_t predecessor = *predecessor_token;
  const hip_bfloat16* predecessor_row =
      predecessor_codebook + (uint64_t)predecessor * selector_rank;

  // Score the low-rank transitions in parallel: kSelectorTransitionLanes
  // threads share each candidate and reduce through shared memory. Thread zero
  // used to walk all selector_top_k x selector_rank products by itself.
  {
    const uint32_t candidate_index = threadIdx.x / kSelectorTransitionLanes;
    const uint32_t part = threadIdx.x % kSelectorTransitionLanes;
    if (candidate_index < selector_top_k) {
      const uint32_t candidate = shared_ids[candidate_index];
      const hip_bfloat16* successor_row =
          successor_codebook + (uint64_t)candidate * selector_rank;
      float partial = 0.0F;
      for (uint32_t rank = part; rank < selector_rank;
           rank += kSelectorTransitionLanes) {
        partial += static_cast<float>(predecessor_row[rank]) *
                   projected_hidden[rank] *
                   static_cast<float>(successor_row[rank]);
      }
      shared_transition[(candidate_index * kSelectorTransitionLanes) + part] =
          partial;
    }
  }
  __syncthreads();

  if (threadIdx.x != 0U) {
    return;
  }

  float top_scores[kMaxSelectorTopK];
  uint32_t top_ids[kMaxSelectorTopK];
  for (uint32_t index = 0; index < selector_top_k; ++index) {
    top_scores[index] = shared_scores[index];
    top_ids[index] = shared_ids[index];
  }

  // A reasoning end proposed earlier in this block starts the answer.
  bool answered = false;
  for (uint32_t i = 0; i < previous_count && !answered; ++i)
    for (uint32_t end = 0; end < sampling.han_end_count; ++end)
      if (previous_tokens[i] == sampling.han_ends[end])
        answered = true;
  const float han_bias =
      answered ? sampling.han_answer_bias : sampling.han_bias;
  const float* const logit_bias =
      answered ? sampling.answer_logit_bias : sampling.logit_bias;

  float best_score = -INFINITY;
  uint32_t best_index = 0;
  float path_scores[kMaxSelectorTopK];
  for (uint32_t candidate_index = 0; candidate_index < selector_top_k;
       ++candidate_index) {
    float transition = 0.0F;
    for (uint32_t part = 0; part < kSelectorTransitionLanes; ++part) {
      transition +=
          shared_transition[(candidate_index * kSelectorTransitionLanes) +
                            part];
    }
    float score = top_scores[candidate_index] + transition;
    const auto id = top_ids[candidate_index];
    if (sampling.frequency_penalty != 0.0F ||
        sampling.presence_penalty != 0.0F || sampling.repeat_penalty != 1.0F) {
      uint32_t generated = 0;
      uint32_t low = 0, high = sampling.penalty_count;
      while (low < high) {
        const auto middle = low + (high - low) / 2;
        if (sampling.penalties[middle].token < id)
          low = middle + 1;
        else
          high = middle;
      }
      if (low < sampling.penalty_count && sampling.penalties[low].token == id)
        generated = sampling.penalties[low].generated_count;
      for (uint32_t i = 0; i < previous_count; ++i)
        generated += previous_tokens[i] == id;
      bool repeated = false;
      if (sampling.repeat_penalty != 1.0F && sampling.repeat_last_n > 0) {
        const auto retained = min(sampling.history_count,
                                  sampling.repeat_last_n > previous_count
                                      ? sampling.repeat_last_n - previous_count
                                      : 0U);
        for (uint32_t i = sampling.history_count - retained;
             i < sampling.history_count; ++i)
          repeated |= sampling.history[i] == id;
        const auto first = previous_count > sampling.repeat_last_n
                               ? previous_count - sampling.repeat_last_n
                               : 0U;
        for (uint32_t i = first; i < previous_count; ++i)
          repeated |= previous_tokens[i] == id;
      }
      if (repeated)
        score = score <= 0.0F ? score * sampling.repeat_penalty
                              : score / sampling.repeat_penalty;
      score -= sampling.frequency_penalty * static_cast<float>(generated);
      if (generated != 0)
        score -= sampling.presence_penalty;
    }
    if (sampling.han_tokens != nullptr &&
        ((sampling.han_tokens[id / 32U] >> (id % 32U)) & 1U))
      score += han_bias;
    if (logit_bias != nullptr)
      score += logit_bias[id];
    path_scores[candidate_index] = score;
    if (score > best_score) {
      best_score = score;
      best_index = candidate_index;
    }
  }

  if (candidate_ids != nullptr) {
    for (uint32_t index = 0; index < selector_top_k; ++index) {
      candidate_ids[index] = top_ids[index];
    }
  }

  if (temperature > 0.0F) {
    const float divisor = fmaxf(temperature, FLT_MIN);
    float denominator = 0.0F;
    for (uint32_t index = 0; index < selector_top_k; ++index) {
      // Subtract before division so a finite, very small temperature cannot
      // overflow both logits and their maximum to infinity.
      const float probability_weight =
          expf((path_scores[index] - best_score) / divisor);
      path_scores[index] = probability_weight;
      denominator += probability_weight;
    }
    const float inverse_denominator = 1.0F / fmaxf(denominator, 1e-30F);
    float threshold =
        fminf(fmaxf(*sample_uniform, 0.0F), 0.99999994F) * denominator;
    uint32_t sampled_index = best_index;
    bool selected = false;
    for (uint32_t index = 0; index < selector_top_k; ++index) {
      const float probability = path_scores[index] * inverse_denominator;
      if (candidate_probabilities != nullptr) {
        candidate_probabilities[index] = probability;
      }
      if (!selected && probability > 0.0F)
        sampled_index = index;
      threshold -= path_scores[index];
      if (threshold < 0.0F && !selected) {
        sampled_index = index;
        selected = true;
      }
    }
    *output_token = top_ids[sampled_index];
    if (output_confidence != nullptr) {
      *output_confidence = path_scores[sampled_index] * inverse_denominator;
    }
  } else {
    *output_token = top_ids[best_index];
    if (candidate_probabilities != nullptr) {
      for (uint32_t index = 0; index < selector_top_k; ++index)
        candidate_probabilities[index] = index == best_index ? 1.0F : 0.0F;
    }
    if (output_confidence != nullptr) {
      *output_confidence = 1.0F;
    }
  }
}

__global__ void dflash_selector_finalize_kernel(
    const float* partial_scores, const uint32_t* partial_ids,
    const float* projected_hidden, const hip_bfloat16* predecessor_codebook,
    const hip_bfloat16* successor_codebook, const uint32_t* predecessor_token,
    uint32_t* output_token, float* output_confidence, float temperature,
    const float* sample_uniform, uint32_t* candidate_ids,
    float* candidate_probabilities, uint32_t partial_count,
    uint32_t selector_rank, uint32_t selector_top_k) {
  FinalizeSelector(partial_scores, partial_ids, projected_hidden,
                   predecessor_codebook, successor_codebook, predecessor_token,
                   output_token, output_confidence, temperature, sample_uniform,
                   candidate_ids, candidate_probabilities, partial_count,
                   selector_rank, selector_top_k);
}

__global__ void dflash_selector_finalize_batch_kernel(
    const float* partial_scores, const uint32_t* partial_ids,
    const float* projected_hidden, const hip_bfloat16* predecessor_codebook,
    const hip_bfloat16* successor_codebook, uint32_t* tokens,
    float* confidences, const float* uniforms, uint32_t* candidate_ids,
    float* candidate_probabilities, const DFlashSelectorSequence* sequences,
    DFlashSelectorSequence single, uint32_t partial_count,
    uint32_t selector_rank, uint32_t selector_top_k) {
  const auto sequence = sequences ? sequences[blockIdx.x] : single;
  const auto token_offset = sequence.row_offset + blockIdx.x;
  __shared__ uint32_t predecessor;
  if (threadIdx.x == 0U)
    predecessor = tokens[token_offset];
  __syncthreads();
  for (uint32_t step = 0; step < sequence.count; ++step) {
    const uint32_t row = sequence.row_offset + step;
    const uint32_t token = token_offset + step;
    const uint64_t partial = uint64_t(row) * partial_count * selector_top_k;
    const uint64_t candidate = uint64_t(row) * selector_top_k;
    FinalizeSelector(
        partial_scores + partial, partial_ids + partial,
        projected_hidden + uint64_t(row) * selector_rank, predecessor_codebook,
        successor_codebook, &predecessor, tokens + token + 1U,
        confidences == nullptr ? nullptr : confidences + row,
        sequence.temperature,
        sequence.temperature > 0.0F ? uniforms + row : nullptr,
        candidate_ids != nullptr ? candidate_ids + candidate : nullptr,
        candidate_probabilities != nullptr ? candidate_probabilities + candidate
                                           : nullptr,
        partial_count, selector_rank, selector_top_k, sequence.sampling,
        tokens + token_offset + 1U, step);
    // Thread zero publishes the predecessor for this sequence's next step.
    // Other sequences own separate token, probability and partial buffers.
    if (threadIdx.x == 0U)
      predecessor = tokens[token + 1U];
    __syncthreads();
  }
}

void LaunchDFlashGroupedDynamicConv(
    const float* input, const float* dynamic_coefficients,
    const float* base_kernel, float* output, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t kernel_size,
    std::uint32_t group_size, std::uint32_t side, hipStream_t stream) {
  const uint64_t total = static_cast<uint64_t>(num_tokens) * hidden_size;
  const uint32_t blocks = static_cast<uint32_t>((total + 255U) / 256U);
  dflash_grouped_dynamic_conv_kernel<<<blocks, 256, 0, stream>>>(
      input, dynamic_coefficients, base_kernel, output, num_tokens, hidden_size,
      kernel_size, group_size, side);
}

void LaunchDFlashSiLUMul(float* gate, const float* up,
                         std::uint32_t total_elements, hipStream_t stream) {
  const uint32_t blocks = (total_elements + 255u) / 256u;
  dflash_silu_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, total_elements);
}

std::size_t DFlashSelectorScratchElements(std::uint32_t vocab_size) noexcept {
  const std::size_t partial_count =
      (static_cast<std::size_t>(vocab_size) + kSelectorTokensPerBlock - 1U) /
      kSelectorTokensPerBlock;
  return partial_count * kMaxSelectorTopK;
}

void LaunchDFlashSelectorStep(
    const float* logits, const float* projected_hidden,
    const void* predecessor_codebook_bf16, const void* successor_codebook_bf16,
    const std::uint32_t* predecessor_token, std::uint32_t* output_token,
    float* output_confidence, float* partial_scores, std::uint32_t* partial_ids,
    float temperature, const float* sample_uniform,
    std::uint32_t* candidate_ids, float* candidate_probabilities,
    std::uint32_t vocab_size, std::uint32_t selector_rank,
    std::uint32_t selector_top_k, hipStream_t stream) {
  if (partial_scores == nullptr || partial_ids == nullptr || vocab_size == 0 ||
      selector_top_k == 0 || selector_top_k > kMaxSelectorTopK ||
      selector_top_k > vocab_size) {
    throw std::invalid_argument("invalid DFlash selector shape or scratch");
  }
  const std::uint32_t partial_count =
      (vocab_size + kSelectorTokensPerBlock - 1U) / kSelectorTokensPerBlock;
  dflash_selector_partial_topk_kernel<<<partial_count, kSelectorThreads, 0,
                                        stream>>>(logits, partial_scores,
                                                  partial_ids, vocab_size,
                                                  selector_top_k, vocab_size);
  dflash_selector_finalize_kernel<<<1, kSelectorThreads, 0, stream>>>(
      partial_scores, partial_ids, projected_hidden,
      static_cast<const hip_bfloat16*>(predecessor_codebook_bf16),
      static_cast<const hip_bfloat16*>(successor_codebook_bf16),
      predecessor_token, output_token, output_confidence, temperature,
      sample_uniform, candidate_ids, candidate_probabilities, partial_count,
      selector_rank, selector_top_k);
}

void LaunchDFlashSelectorBatch(
    const float* logits, const float* projected_hidden,
    const void* predecessor_codebook_bf16, const void* successor_codebook_bf16,
    std::uint32_t* tokens, float* confidences, float* partial_scores,
    std::uint32_t* partial_ids, const float* uniforms,
    std::uint32_t* candidate_ids, float* candidate_probabilities,
    std::span<const DFlashSelectorSequence> sequences,
    DFlashSelectorSequence* device_sequences, std::uint32_t vocab_size,
    std::uint32_t selector_rank, std::uint32_t selector_top_k,
    hipStream_t stream, std::uint32_t row_stride) {
  if (!row_stride)
    row_stride = vocab_size;
  if (row_stride < vocab_size || sequences.empty() ||
      (sequences.size() > 1 && !device_sequences) || logits == nullptr ||
      projected_hidden == nullptr || predecessor_codebook_bf16 == nullptr ||
      successor_codebook_bf16 == nullptr || tokens == nullptr ||
      partial_scores == nullptr || partial_ids == nullptr || vocab_size == 0 ||
      selector_rank == 0 || selector_top_k == 0 ||
      selector_top_k > kMaxSelectorTopK || selector_top_k > vocab_size)
    throw std::invalid_argument("invalid DFlash selector batch or scratch");
  if (sequences.size() > std::numeric_limits<std::uint32_t>::max())
    throw std::length_error(
        "DFlash selector batch exceeds token address range");
  std::uint32_t rows = 0;
  for (std::size_t index = 0; index < sequences.size(); ++index) {
    const auto sequence = sequences[index];
    if (sequence.row_offset != rows || sequence.count == 0 ||
        sequence.count > std::numeric_limits<std::uint32_t>::max() -
                             sequences.size() - rows ||
        !std::isfinite(sequence.temperature) || sequence.temperature < 0.0F ||
        (sequence.temperature > 0.0F && uniforms == nullptr))
      throw std::invalid_argument("invalid DFlash selector sequence");
    rows += sequence.count;
  }
  if (device_sequences &&
      hipMemcpyAsync(device_sequences, sequences.data(), sequences.size_bytes(),
                     hipMemcpyHostToDevice, stream) != hipSuccess)
    throw std::runtime_error("DFlash selector sequence upload failed");
  const auto partial_count = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(vocab_size) + kSelectorTokensPerBlock - 1U) /
      kSelectorTokensPerBlock);
  dflash_selector_partial_topk_kernel<<<dim3(partial_count, rows),
                                        kSelectorThreads, 0, stream>>>(
      logits, partial_scores, partial_ids, vocab_size, selector_top_k,
      row_stride);
  dflash_selector_finalize_batch_kernel<<<sequences.size(), kSelectorThreads, 0,
                                          stream>>>(
      partial_scores, partial_ids, projected_hidden,
      static_cast<const hip_bfloat16*>(predecessor_codebook_bf16),
      static_cast<const hip_bfloat16*>(successor_codebook_bf16), tokens,
      confidences, uniforms, candidate_ids, candidate_probabilities,
      device_sequences, sequences.front(), partial_count, selector_rank,
      selector_top_k);
}

}  // namespace gufo::hip::kernels
#endif  // defined(ENGINE_ENABLE_HIP)
