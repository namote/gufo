#include "src/models/qwen3_asr/hip/audio_ops.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "src/kernels/rocm/activation/rounded.hpp"
#include "src/kernels/rocm/attention/rounded_rows.hpp"

namespace gufo::models::qwen3_asr::hip {
namespace g = ::gufo::hip;
namespace {

constexpr std::size_t kMelBins = 128;
constexpr std::size_t kChunkFrames = 100;
constexpr std::size_t kConvChannels = 480;
constexpr std::size_t kConvFrequency = 16;
constexpr std::size_t kConvTime = 13;
constexpr std::size_t kConvFlattened = kConvChannels * kConvFrequency;
constexpr std::size_t kHidden = 1024;

}  // namespace

void LaunchChunkLogMel(const float* input, void* output_bfloat16,
                       std::size_t frames, std::size_t chunks,
                       hipStream_t stream) {
  g::elementwise::Transform(
      chunks * kMelBins * kChunkFrames, stream, [=] __device__(size_t i) {
        const size_t t = i % kChunkFrames,
                     chunk = i / (kChunkFrames * kMelBins),
                     mel = i / kChunkFrames % kMelBins,
                     source = chunk * kChunkFrames + t;
        static_cast<hip_bfloat16*>(output_bfloat16)[i] =
            hip_bfloat16(source < frames ? input[mel * frames + source] : 0.F);
      });
}

void LaunchBiasGelu(void* values_bfloat16, const void* bias_bfloat16,
                    std::size_t elements, std::size_t channels,
                    std::size_t spatial_size, hipStream_t stream) {
  g::activation::RoundedBias<g::activation::BiasFunction::Gelu>(
      static_cast<const hip_bfloat16*>(values_bfloat16),
      static_cast<const hip_bfloat16*>(bias_bfloat16), nullptr,
      static_cast<hip_bfloat16*>(values_bfloat16), elements, channels,
      spatial_size, stream);
}

void LaunchConvOutputLayout(const void* input_bfloat16, void* output_bfloat16,
                            std::size_t chunks, hipStream_t stream) {
  g::elementwise::Transform(
      chunks * kConvTime * kConvFlattened, stream, [=] __device__(size_t i) {
        const auto f = i % kConvFlattened, r = i / kConvFlattened,
                   source = (r / kConvTime * kConvFlattened + f) * kConvTime +
                            r % kConvTime;
        static_cast<hip_bfloat16*>(output_bfloat16)[i] =
            static_cast<const hip_bfloat16*>(input_bfloat16)[source];
      });
}

void LaunchAddPositionAndCompact(const float* projected, float* compact_output,
                                 std::size_t feature_frames, std::size_t chunks,
                                 hipStream_t stream) {
  if (!chunks)
    return;
  const size_t rows = (chunks - 1) * kConvTime +
                      (feature_frames - (chunks - 1) * kChunkFrames + 7) / 8;
  g::elementwise::Transform(rows * kHidden, stream, [=] __device__(size_t i) {
    const auto d = i % kHidden, t = i / kHidden % kConvTime;
    const float phase = t * expf((-logf(10000.F) / float(kHidden / 2 - 1)) *
                                 (d % (kHidden / 2)));
    const float p = d < kHidden / 2 ? sinf(phase) : cosf(phase);
    compact_output[i] = g::activation::RoundBF(
        g::activation::RoundBF(projected[i]) + g::activation::RoundBF(p));
  });
}

void LaunchLayerNormToBfloat16(const float* input, const void* weight_bfloat16,
                               const void* bias_bfloat16, void* output_bfloat16,
                               std::size_t rows, std::size_t columns,
                               float epsilon, hipStream_t stream) {
  g::norm::AffineRows(
      rows, columns, epsilon, true, stream,
      [=] __device__(size_t r, size_t d) { return input[r * columns + d]; },
      [=] __device__(size_t r, size_t d, float unit) {
        static_cast<hip_bfloat16*>(output_bfloat16)[r * columns + d] =
            hip_bfloat16(
                unit * float(static_cast<const hip_bfloat16*>(
                           weight_bfloat16)[d]) +
                float(static_cast<const hip_bfloat16*>(bias_bfloat16)[d]));
      });
}

void LaunchBiasRoundBfloat16(float* values, const void* bias_bfloat16,
                             std::size_t rows, std::size_t columns,
                             hipStream_t stream) {
  g::activation::RoundedBias<g::activation::BiasFunction::None>(
      values, static_cast<const hip_bfloat16*>(bias_bfloat16), values, nullptr,
      rows * columns, columns, 1, stream);
}

void LaunchResidualAddBfloat16(float* residual, const float* update,
                               std::size_t elements, hipStream_t stream) {
  g::elementwise::Transform(elements, stream, [=] __device__(size_t i) {
    residual[i] = g::activation::RoundBF(residual[i] + update[i]);
  });
}

void LaunchBiasGeluToBfloat16(const float* input, const void* bias_bfloat16,
                              void* output_bfloat16, std::size_t rows,
                              std::size_t columns, hipStream_t stream) {
  g::activation::RoundedBias<g::activation::BiasFunction::Gelu>(
      input, static_cast<const hip_bfloat16*>(bias_bfloat16), nullptr,
      static_cast<hip_bfloat16*>(output_bfloat16), rows * columns, columns, 1,
      stream);
}

void LaunchSegmentedSelfAttention(const float* query, const float* key,
                                  const float* value, float* output,
                                  void* output_bfloat16, std::size_t tokens,
                                  std::size_t segment_tokens, std::size_t heads,
                                  std::size_t head_dim, hipStream_t stream) {
  g::attention::RoundProbabilityAttention(
      {query, key, value, output, static_cast<hip_bfloat16*>(output_bfloat16),
       heads, heads, head_dim, tokens, head_dim, heads * head_dim, 0,
       segment_tokens},
      tokens, stream);
}

void LaunchAllFinite(const float* values, std::size_t count,
                     std::uint32_t* finite, hipStream_t stream) {
  g::elementwise::Transform(count, stream, [=] __device__(size_t i) {
    if (!isfinite(values[i]))
      atomicExch(finite, 0U);
  });
}

}  // namespace gufo::models::qwen3_asr::hip

#endif
