#pragma once

#include "src/core/sampling.hpp"
#include "src/kernels/rocm/sampling/candidates.hpp"
#include "src/kernels/rocm/sampling/scores.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::verification {
__device__ __forceinline__ PenaltyArgmaxCandidate
BetterPenaltyCandidate(PenaltyArgmaxCandidate a, PenaltyArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ PenaltyArgmaxCandidate PenaltyArgmaxBlock(
    PenaltyArgmaxCandidate best, PenaltyArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1)
    best = BetterPenaltyCandidate(
        best, {__shfl_xor(best.value, offset), __shfl_xor(best.index, offset)});
  if (lane == 0)
    shared[wave] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kCandidateThreads / 32; ++w)
      best = BetterPenaltyCandidate(best, shared[w]);
  }
  return best;
}

template<class Penalties>
__global__ void PenaltyArgmaxPartialKernel(const float* logits,
                                           Penalties penalties, float repeat,
                                           float frequency, float presence,
                                           PenaltyArgmaxCandidate* partial,
                                           std::uint32_t vocab,
                                           std::uint32_t row_stride) {
  __shared__ PenaltyArgmaxCandidate shared[kCandidateThreads / 32];
  const unsigned row = blockIdx.y;
  const auto* src = logits + std::size_t(row) * row_stride;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (unsigned token = blockIdx.x * kCandidateThreads + threadIdx.x;
       token < vocab; token += kArgmaxParts * kCandidateThreads) {
    if (!isfinite(src[token]))
      continue;
    auto begin = penalties.offsets[row];
    auto end = penalties.offsets[row + 1];
    while (begin < end) {
      const auto mid = begin + (end - begin) / 2;
      if (penalties.penalties[mid].token < token)
        begin = mid + 1;
      else
        end = mid;
    }
    double value = src[token];
    if (begin < penalties.offsets[row + 1] &&
        penalties.penalties[begin].token == token) {
      const auto penalty = penalties.penalties[begin];
      // Preserve the CPU's FP64 operations. In particular, do not narrow
      // the adjusted logit before comparing close candidates.
      if (penalty.repeated && repeat != 1.0F)
        value = value <= 0 ? __dmul_rn(value, double(repeat))
                           : __ddiv_rn(value, double(repeat));
      value = __dadd_rn(value, -__dmul_rn(double(frequency),
                                          double(penalty.generated_count)));
      if (penalty.generated_count != 0)
        value = __dadd_rn(value, -double(presence));
    }
    if (penalties.han_tokens != nullptr &&
        ((penalties.han_tokens[token / 32U] >> (token % 32U)) & 1U))
      value = __dadd_rn(value, penalties.han_bias[row]);
    if (penalties.logit_bias[row] != nullptr)
      value = __dadd_rn(value, double(penalties.logit_bias[row][token]));
    best =
        BetterPenaltyCandidate(best, {value, static_cast<std::int32_t>(token)});
  }
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    partial[row * kArgmaxParts + blockIdx.x] = best;
}

__global__ void PenaltyArgmaxFinishKernel(const float* logits,
                                          const PenaltyArgmaxCandidate* partial,
                                          ArgmaxCandidate* out,
                                          std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kCandidateThreads / 32];
  const auto row = blockIdx.x;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts)
    best = partial[row * kArgmaxParts + threadIdx.x];
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    out[row] =
        best.index < vocab
            ? ArgmaxCandidate{logits[std::size_t(row) * vocab + best.index],
                              best.index}
            : ArgmaxCandidate{NAN, -1};
}

__global__ void GatherArgmaxCandidatesKernel(const float* logits,
                                             const std::uint32_t* ids,
                                             ArgmaxCandidate* out,
                                             std::uint32_t rows,
                                             std::uint32_t vocab) {
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) {
    const auto id = ids[row];
    out[row] = id < vocab
                   ? ArgmaxCandidate{logits[std::size_t(row) * vocab + id],
                                     static_cast<std::int32_t>(id)}
                   : ArgmaxCandidate{NAN, -1};
  }
}

template<bool First, unsigned Keep, class Penalties>
__global__ void VerificationCandidateTileKernel(
    const float* logits, Penalties penalties, const std::uint32_t* input,
    std::uint32_t* output, std::uint32_t size, std::uint32_t vocab,
    std::uint32_t stride, std::uint32_t row_stride) {
  __shared__ unsigned excluded[kCandidateTile / 32];
  __shared__ unsigned first_penalty;
  const unsigned row = blockIdx.y;
  const auto begin = blockIdx.x * kCandidateTile;
  if constexpr (First) {
    if (threadIdx.x < kCandidateTile / 32)
      excluded[threadIdx.x] = 0;
    if (threadIdx.x == 0) {
      auto lo = penalties.offsets[row];
      auto hi = penalties.offsets[row + 1];
      while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (penalties.penalties[mid].token < begin)
          lo = mid + 1;
        else
          hi = mid;
      }
      first_penalty = lo;
    }
    __syncthreads();
    for (auto i = first_penalty + threadIdx.x; i < penalties.offsets[row + 1];
         i += blockDim.x) {
      const auto token = penalties.penalties[i].token;
      if (token >= begin + kCandidateTile)
        break;
      const auto offset = token - begin;
      atomicOr(&excluded[offset / 32], 1U << (offset % 32));
    }
    __syncthreads();
  }
  std::uint64_t keys[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto offset = threadIdx.x * 4 + j;
    const auto i = begin + offset;
    auto id = i < size ? (First ? i : input[std::size_t(row) * stride + i])
                       : UINT32_MAX;
    if constexpr (First) {
      if ((excluded[offset / 32] >> (offset % 32)) & 1U)
        id = UINT32_MAX;
    }
    float value =
        id < vocab ? logits[std::size_t(row) * row_stride + id] : -INFINITY;
    // Every pass ranks the same key: the logit plus its Han and logit-bias
    // offsets.
    if (penalties.han_tokens != nullptr && id < vocab &&
        ((penalties.han_tokens[id / 32U] >> (id % 32U)) & 1U))
      value += static_cast<float>(penalties.han_bias[row]);
    if (penalties.logit_bias[row] != nullptr && id < vocab)
      value += penalties.logit_bias[row][id];
    // Drop the ID too: a subsequent pass must never resurrect an excluded
    // or nonfinite entry by reading its original logit.
    keys[j] = isfinite(value) ? CandidateKey(value, id) : 0;
  }
  SortCandidateKeys(keys);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto rank = threadIdx.x * 4 + j;
    if (rank < Keep)
      output[std::size_t(row) * stride + blockIdx.x * Keep + rank] =
          UINT32_MAX - static_cast<std::uint32_t>(keys[j]);
  }
}

template<unsigned Keep, class Penalties>
__global__ void GatherVerificationCandidatesKernel(
    const float* logits, Penalties penalties, const std::uint32_t* ids,
    sampling::LogitCandidate* out, std::uint32_t vocab, std::uint32_t stride,
    std::uint32_t row_stride) {
  const auto row = blockIdx.x;
  const auto count = Keep + penalties.offsets[row + 1] - penalties.offsets[row];
  auto* destination = out + row * Keep + penalties.offsets[row];
  for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
    const auto id =
        i < Keep ? ids[std::size_t(row) * stride + i]
                 : penalties.penalties[penalties.offsets[row] + i - Keep].token;
    destination[i] =
        id < vocab
            ? sampling::LogitCandidate{id,
                                       logits[std::size_t(row) * row_stride +
                                              id]}
            : sampling::LogitCandidate{UINT32_MAX, -INFINITY};
  }
}

/// ScoreLogprobs: one block per row. Pass 1 takes the row maximum and flags
/// NaN or +inf; pass 2 sums exp(x - max) in FP64 from FP32 exponentials, so
/// the sum carries only the exponentials' rounding (about 1e-7 relative),
/// not the order of about 250k additions. The target term is formed in FP64
/// from the original logits, as sampling::CollectLogprobs does.
__global__ void ScoreLogprobsKernel(const float* logits,
                                    const std::int32_t* targets,
                                    ScoredLogprob* out, std::uint32_t vocab) {
  __shared__ float shared_max[kCandidateThreads / 32];
  __shared__ unsigned shared_bad[kCandidateThreads / 32];
  __shared__ double shared_sum[kCandidateThreads / 32];
  const std::uint32_t r = blockIdx.x;
  const float* row = logits + static_cast<std::size_t>(r) * vocab;
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  float maximum = -INFINITY;
  unsigned bad = 0;
  for (std::uint32_t i = threadIdx.x; i < vocab; i += kCandidateThreads) {
    const float x = row[i];
    bad |= (isnan(x) || x == INFINITY) ? 1u : 0u;
    maximum = fmaxf(maximum, x);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    maximum = fmaxf(maximum, XorLane(maximum, offset));
    bad |= XorLane(bad, offset);
  }
  if (lane == 0) {
    shared_max[wave] = maximum;
    shared_bad[wave] = bad;
  }
  __syncthreads();
  maximum = shared_max[0];
  bad = shared_bad[0];
  for (unsigned w = 1; w < kCandidateThreads / 32; ++w) {
    maximum = fmaxf(maximum, shared_max[w]);
    bad |= shared_bad[w];
  }
  double sum = 0.0;
  for (std::uint32_t i = threadIdx.x; i < vocab; i += kCandidateThreads)
    sum += static_cast<double>(expf(row[i] - maximum));
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_xor(sum, offset);
  if (lane == 0)
    shared_sum[wave] = sum;
  __syncthreads();
  if (threadIdx.x != 0)
    return;
  sum = 0.0;
  for (unsigned w = 0; w < kCandidateThreads / 32; ++w)
    sum += shared_sum[w];
  const std::int32_t target = targets[r];
  const bool valid = bad == 0 && isfinite(maximum) && target >= 0 &&
                     static_cast<std::uint32_t>(target) < vocab;
  out[r].nonfinite = valid ? 0u : 1u;
  out[r].logprob =
      valid
          ? (static_cast<double>(row[target]) - static_cast<double>(maximum)) -
                log(sum)
          : 0.0;
}

__global__ void MaskDraftLogitsKernel(float* logits, const std::int32_t* table,
                                      std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && table[i] < 0)
    logits[i] = -INFINITY;
}

__global__ void GatherDraftLogitsKernel(float* logits,
                                        const std::int32_t* table,
                                        std::uint32_t prefix, std::uint32_t n) {
  // One block: every read finishes before any write, so the table rows can
  // overwrite the logits they are gathered from.
  const std::uint32_t i = threadIdx.x;
  float value = -INFINITY;
  if (i < n && table[i] >= 0)
    value = logits[table[i]];
  __syncthreads();
  if (i < n)
    logits[prefix + i] = value;
}

__global__ void RemapDraftIdsKernel(std::uint32_t* ids, std::uint32_t n,
                                    std::uint32_t prefix,
                                    const std::int32_t* table,
                                    std::uint32_t table_rows) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || ids[i] < prefix)
    return;
  // A row past the table reads as an empty slot (-1), not past the table.
  const std::uint32_t row = ids[i] - prefix;
  ids[i] =
      row < table_rows ? static_cast<std::uint32_t>(table[row]) : UINT32_MAX;
}

}  // namespace gufo::hip::verification
