#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cstdint>

#include "src/kernels/rocm/sampling/candidates.hpp"
#include "src/kernels/rocm/sampling/penalty.hpp"

namespace gufo::hip::transition {
constexpr uint32_t kMaxSelectorTopK = 16;
constexpr uint32_t kSelectorTransitionLanes = 8;

template<class Sampling>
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
    uint32_t selector_rank, uint32_t selector_top_k, const Sampling& sampling,
    // Earlier iterations of this kernel write this history. Reload it for
    // each conditional q; cached read-only loads break sampled replay.
    const volatile uint32_t* previous_tokens = nullptr,
    uint32_t previous_count = 0) {
  // Merge retained tile winners by sorting each next chunk together with
  // the previous prefix. Only the best K keys survive the block-wide sort.
  __shared__ std::uint64_t winners[kMaxSelectorTopK];
  __shared__ uint32_t shared_ids[kMaxSelectorTopK];
  __shared__ float path_scores[kMaxSelectorTopK];
  __shared__ float
      shared_transition[kMaxSelectorTopK * kSelectorTransitionLanes];
  const std::size_t total = std::size_t(partial_count) * selector_top_k;
  const unsigned fresh = kCandidateTile - selector_top_k;
  for (std::size_t first = 0; first < total; first += fresh) {
    std::uint64_t keys[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned i = threadIdx.x * 4 + j;
      if (i < selector_top_k)
        keys[j] = first ? winners[i] : 0;
      else {
        const auto idx = first + i - selector_top_k;
        keys[j] = idx < total && partial_scores[idx] > -INFINITY
                      ? CandidateKey(partial_scores[idx], partial_ids[idx])
                      : 0;
      }
    }
    SortCandidateKeys(keys);
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned i = threadIdx.x * 4 + j;
      if (i < selector_top_k)
        winners[i] = keys[j];
    }
    __syncthreads();
  }
  if (threadIdx.x < selector_top_k) {
    const auto key = winners[threadIdx.x];
    const auto ordered = static_cast<uint32_t>(key >> 32);
    path_scores[threadIdx.x] =
        key ? __uint_as_float(ordered ^
                              (ordered >> 31 ? 0x80000000U : UINT32_MAX))
            : -INFINITY;
    shared_ids[threadIdx.x] = key ? UINT32_MAX - static_cast<uint32_t>(key) : 0;
  }
  __syncthreads();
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

  for (uint32_t candidate_index = 0; candidate_index < selector_top_k;
       ++candidate_index) {
    float transition = 0.0F;
    for (uint32_t part = 0; part < kSelectorTransitionLanes; ++part) {
      transition +=
          shared_transition[(candidate_index * kSelectorTransitionLanes) +
                            part];
    }
    float score = path_scores[candidate_index] + transition;
    const auto id = shared_ids[candidate_index];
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
      score =
          AdjustPenalty(score, repeated, generated, sampling.repeat_penalty,
                        sampling.frequency_penalty, sampling.presence_penalty);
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
      candidate_ids[index] = shared_ids[index];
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
    *output_token = shared_ids[sampled_index];
    if (output_confidence != nullptr) {
      *output_confidence = path_scores[sampled_index] * inverse_denominator;
    }
  } else {
    *output_token = shared_ids[best_index];
    if (candidate_probabilities != nullptr) {
      for (uint32_t index = 0; index < selector_top_k; ++index)
        candidate_probabilities[index] = index == best_index ? 1.0F : 0.0F;
    }
    if (output_confidence != nullptr) {
      *output_confidence = 1.0F;
    }
  }
}

template<class Sequence>
__global__ void SelectTransitionRows(
    const float* partial_scores, const uint32_t* partial_ids,
    const float* projected_hidden, const hip_bfloat16* predecessor_codebook,
    const hip_bfloat16* successor_codebook, const uint32_t* anchors,
    uint32_t* tokens, float* confidences, const float* uniforms,
    uint32_t* candidate_ids, float* candidate_probabilities,
    const Sequence* sequences, Sequence single, uint32_t partial_count,
    uint32_t selector_rank, uint32_t selector_top_k) {
  const auto& sequence = sequences ? sequences[blockIdx.x] : single;
  const auto token_offset = sequence.row_offset + blockIdx.x;
  __shared__ uint32_t predecessor;
  if (threadIdx.x == 0U)
    predecessor = anchors ? *anchors : tokens[token_offset];
  __syncthreads();
  for (uint32_t step = 0; step < sequence.count; ++step) {
    const uint32_t row = sequence.row_offset + step;
    uint32_t* destination = tokens + token_offset + step + (anchors ? 0U : 1U);
    const uint64_t partial = uint64_t(row) * partial_count * selector_top_k;
    const uint64_t candidate = uint64_t(row) * selector_top_k;
    FinalizeSelector(
        partial_scores + partial, partial_ids + partial,
        projected_hidden + uint64_t(row) * selector_rank, predecessor_codebook,
        successor_codebook, &predecessor, destination,
        confidences == nullptr ? nullptr : confidences + row,
        sequence.temperature,
        sequence.temperature > 0.0F ? uniforms + row : nullptr,
        candidate_ids != nullptr ? candidate_ids + candidate : nullptr,
        candidate_probabilities != nullptr ? candidate_probabilities + candidate
                                           : nullptr,
        partial_count, selector_rank, selector_top_k, sequence.sampling,
        destination - step, step);
    // Thread zero publishes the predecessor for this sequence's next step.
    // Other sequences own separate token, probability and partial buffers.
    if (threadIdx.x == 0U)
      predecessor = *destination;
    __syncthreads();
  }
}

}  // namespace gufo::hip::transition
