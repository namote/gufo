#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "src/kernels/rocm/activation/swiglu.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/recurrent/grouped_conv.hpp"
#include "src/kernels/rocm/sampling/candidates.hpp"
#include "src/kernels/rocm/sampling/transition.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"

namespace gufo::hip::kernels {
using transition::kMaxSelectorTopK;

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

void LaunchDFlashGroupedDynamicConv(
    const float* input, const float* dynamic_coefficients,
    const float* base_kernel, float* output, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t kernel_size,
    std::uint32_t group_size, std::uint32_t side, hipStream_t stream) {
  const uint64_t total = static_cast<uint64_t>(num_tokens) * hidden_size;
  const uint32_t blocks = static_cast<uint32_t>((total + 255U) / 256U);
  recurrent::GroupedDynamicConvKernel<<<blocks, 256, 0, stream>>>(
      input, dynamic_coefficients, base_kernel, output, num_tokens, hidden_size,
      kernel_size, group_size, side);
}

void LaunchDFlashSiLUMul(float* gate, const float* up,
                         std::uint32_t total_elements, hipStream_t stream) {
  activation::SwiGlu(gate, up, gate, nullptr, 1, total_elements, total_elements,
                     stream);
}

std::size_t DFlashSelectorScratchElements(std::uint32_t vocab_size) noexcept {
  const std::size_t partial_count =
      (static_cast<std::size_t>(vocab_size) + kCandidateTile - 1U) /
      kCandidateTile;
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
      (vocab_size + kCandidateTile - 1U) / kCandidateTile;
  SamplingCandidateTileKernel<true>
      <<<partial_count, kCandidateThreads, 0, stream>>>(
          logits, nullptr, partial_ids, partial_scores, vocab_size, vocab_size,
          selector_top_k, vocab_size);
  transition::SelectTransitionRows<DFlashSelectorSequence>
      <<<1, kCandidateThreads, 0, stream>>>(
          partial_scores, partial_ids, projected_hidden,
          static_cast<const hip_bfloat16*>(predecessor_codebook_bf16),
          static_cast<const hip_bfloat16*>(successor_codebook_bf16),
          predecessor_token, output_token, output_confidence, sample_uniform,
          candidate_ids, candidate_probabilities, nullptr, {1, temperature, {}},
          partial_count, selector_rank, selector_top_k);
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
      (static_cast<std::uint64_t>(vocab_size) + kCandidateTile - 1U) /
      kCandidateTile);
  SamplingCandidateTileKernel<true>
      <<<dim3(partial_count, rows), kCandidateThreads, 0, stream>>>(
          logits, nullptr, partial_ids, partial_scores, vocab_size, vocab_size,
          selector_top_k, row_stride);
  transition::SelectTransitionRows<DFlashSelectorSequence>
      <<<sequences.size(), kCandidateThreads, 0, stream>>>(
          partial_scores, partial_ids, projected_hidden,
          static_cast<const hip_bfloat16*>(predecessor_codebook_bf16),
          static_cast<const hip_bfloat16*>(successor_codebook_bf16), nullptr,
          tokens, confidences, uniforms, candidate_ids, candidate_probabilities,
          device_sequences, sequences.front(), partial_count, selector_rank,
          selector_top_k);
}

}  // namespace gufo::hip::kernels
#endif  // defined(ENGINE_ENABLE_HIP)
