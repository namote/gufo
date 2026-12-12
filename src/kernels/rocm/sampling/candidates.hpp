#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <hipcub/block/block_radix_sort.hpp>
#include <stdexcept>

namespace gufo::hip {

inline constexpr unsigned kCandidateThreads = 256;
inline constexpr unsigned kCandidateTile = 4 * kCandidateThreads;

constexpr std::size_t CandidateTiles(std::size_t size) {
  return size / kCandidateTile + (size % kCandidateTile != 0);
}

__device__ inline std::uint64_t CandidateKey(float value, std::uint32_t id) {
  // Map -0 to +0 on the bits: device fast math drops signed zeros, so a float
  // `value == 0 ? 0 : value` folds to `value` and splits the +-0 ties.
  auto bits = __float_as_uint(value);
  bits = (bits & 0x7FFFFFFFU) == 0 ? 0U : bits;
  const auto ordered = bits & 0x80000000U ? ~bits : bits ^ 0x80000000U;
  return (static_cast<std::uint64_t>(ordered) << 32) |
         (UINT32_MAX - static_cast<std::uint32_t>(id));
}

__device__ inline void SortCandidateKeys(std::uint64_t (&keys)[4]) {
  using Sort = hipcub::BlockRadixSort<std::uint64_t, kCandidateThreads, 4>;
  __shared__ typename Sort::TempStorage scratch;
  Sort(scratch).SortDescending(keys);
}

// A token outside its tile's top Keep cannot enter the
// global top Keep. Reduce bounded tile winners instead of sorting the whole
// vocabulary. The ordered float bits and original ID preserve radix ordering,
// lowest-ID ties and signed-zero equivalence, including after penalties.
// Tiles retain their own ordered prefix. When reducing multiple rows the
// row strides locate the original scores and packed per-tile winners.
template<bool PartialScores = false>
__global__ void SamplingCandidateTileKernel(
    const float* logits, const std::uint32_t* input, std::uint32_t* output,
    float* scores, std::size_t size, std::size_t vocab_size, unsigned keep,
    std::size_t row_stride = 0, std::size_t result_stride = 0) {
  logits += std::size_t(blockIdx.y) * row_stride;
  // Intermediate reductions are packed, independent of logit padding
  // and the final record layout.
  if (input)
    input += std::size_t(blockIdx.y) * size;
  const std::size_t out_base =
      std::size_t(blockIdx.y) *
          (result_stride ? result_stride : std::size_t(gridDim.x) * keep) +
      blockIdx.x * keep;
  std::uint64_t keys[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto index = blockIdx.x * kCandidateTile + threadIdx.x * 4 + j;
    const auto id = index < size ? (input ? input[index] : index) : UINT32_MAX;
    keys[j] = 0;
    if (id < vocab_size) {
      const float raw = logits[id];
      if constexpr (PartialScores) {
        // An absent unary candidate has score -inf and ID zero.
        if (!(raw > -INFINITY))
          continue;
      }
      const float value = PartialScores || isfinite(raw) ? raw : -INFINITY;
      keys[j] = CandidateKey(value, id);
    }
  }
  SortCandidateKeys(keys);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto rank = threadIdx.x * 4 + j;
    if (rank < (PartialScores ? keep : min(std::size_t{keep}, size))) {
      const auto id = UINT32_MAX - static_cast<std::uint32_t>(keys[j]);
      output[out_base + rank] = PartialScores && id == UINT32_MAX ? 0 : id;
      if (scores)
        scores[out_base + rank] =
            id < vocab_size && (PartialScores || isfinite(logits[id]))
                ? logits[id]
                : -INFINITY;
    }
  }
}

template<unsigned Keep>
void SelectCandidates(const float* logits, std::uint32_t* ids,
                      std::uint32_t* scratch_ids, float* scores,
                      std::size_t vocab_size, hipStream_t stream,
                      unsigned rows = 1, std::size_t row_stride = 0,
                      std::size_t result_stride = 0) {
  if (!rows || rows > UINT16_MAX || !vocab_size ||
      (row_stride && row_stride < vocab_size) ||
      (result_stride && result_stride < Keep))
    throw std::invalid_argument("invalid candidate reduction shape");
  unsigned passes = 1;
  for (auto size = vocab_size; size > kCandidateTile;
       size = CandidateTiles(size) * Keep)
    ++passes;
  auto* destination = passes % 2 != 0 ? ids : scratch_ids;
  const std::uint32_t* source = nullptr;
  auto size = vocab_size;
  for (;;) {
    const auto blocks = CandidateTiles(size);
    SamplingCandidateTileKernel<><<<dim3(static_cast<unsigned>(blocks), rows),
                                    kCandidateThreads, 0, stream>>>(
        logits, source, destination, blocks == 1 ? scores : nullptr, size,
        vocab_size, Keep, row_stride ? row_stride : vocab_size,
        blocks == 1 ? result_stride : 0);
    if (blocks == 1)
      break;
    size = blocks * Keep;
    source = destination;
    destination = destination == ids ? scratch_ids : ids;
  }
}

}  // namespace gufo::hip
