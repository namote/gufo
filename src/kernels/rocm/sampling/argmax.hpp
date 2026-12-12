#ifndef GUFO_KERNELS_ROCM_SAMPLING_ARGMAX_HPP_
#define GUFO_KERNELS_ROCM_SAMPLING_ARGMAX_HPP_

// GPU greedy token selection over FP32 logits: the largest finite logit, the
// lowest token ID among equal values. Used by the Qwen3.8-27B, qwen4exp and
// Qwen3-TTS runtimes.

#include <cstddef>
#include <cstdint>
#include <span>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::hip {

/// The token an argmax or sampler yields when no logit is finite.
inline constexpr std::uint32_t kInvalidSampleToken = UINT32_MAX;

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

/// Return the invalid sentinel if any logit is non-finite or the row is empty.
void LaunchCheckedArgmax(const float* logits, std::uint32_t* out,
                         std::size_t vocab_size, std::span<float> scratch,
                         hipStream_t stream);

/// Index of std::max_element per row, including infinities and a leading NaN.
void LaunchRowMaxElement(const float* logits, std::uint32_t* out_tokens,
                         std::size_t rows, std::size_t vocab_size,
                         std::span<float> scratch, hipStream_t stream,
                         std::size_t row_stride = 0);
}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
#endif  // GUFO_KERNELS_ROCM_SAMPLING_ARGMAX_HPP_
