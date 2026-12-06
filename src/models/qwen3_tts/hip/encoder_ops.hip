#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen3_tts/hip/encoder_ops.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "src/kernels/rocm/activation/rounded.hpp"
#include "src/kernels/rocm/convolution/time.hpp"
#include "src/kernels/rocm/norm/columns.hpp"

namespace gufo::models::qwen3_tts::hip {
namespace g = ::gufo::hip;
namespace {

constexpr std::size_t kThreads = 256;

__global__ void QuantizeCodebookKernel(
    float* residual, const float* embedding, std::uint32_t* codes,
    std::size_t dimension, std::size_t codebook_size, std::size_t code_groups,
    std::size_t group_index, bool update_residual) {
  const std::size_t frame = blockIdx.x;
  extern __shared__ unsigned char storage[];
  auto* distances = reinterpret_cast<float*>(storage);
  auto* indices = reinterpret_cast<std::uint32_t*>(distances + blockDim.x);
  float best_distance = std::numeric_limits<float>::infinity();
  std::uint32_t best_code = 0;
  for (std::size_t code = threadIdx.x; code < codebook_size;
       code += blockDim.x) {
    float distance = 0.0F;
    for (std::size_t dim = 0; dim < dimension; ++dim) {
      const float centroid = embedding[dim * codebook_size + code];
      const float difference = residual[frame * dimension + dim] - centroid;
      distance = fmaf(difference, difference, distance);
    }
    if (distance < best_distance) {
      best_distance = distance;
      best_code = static_cast<std::uint32_t>(code);
    }
  }
  distances[threadIdx.x] = best_distance;
  indices[threadIdx.x] = best_code;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2; stride != 0; stride >>= 1U) {
    if (threadIdx.x < stride) {
      const float candidate = distances[threadIdx.x + stride];
      const std::uint32_t candidate_index = indices[threadIdx.x + stride];
      if (candidate < distances[threadIdx.x] ||
          (candidate == distances[threadIdx.x] &&
           candidate_index < indices[threadIdx.x])) {
        distances[threadIdx.x] = candidate;
        indices[threadIdx.x] = candidate_index;
      }
    }
    __syncthreads();
  }
  const std::uint32_t code = indices[0];
  if (threadIdx.x == 0) {
    codes[frame * code_groups + group_index] = code;
  }
  if (update_residual) {
    for (std::size_t dim = threadIdx.x; dim < dimension; dim += blockDim.x) {
      const std::size_t index = frame * dimension + dim;
      residual[index] = g::activation::RoundBF(
          residual[index] - embedding[dim * codebook_size + code]);
    }
  }
}

}  // namespace

void LaunchEncoderConv1dIm2Col(
    const float* input, float* columns, std::size_t input_length,
    std::size_t input_channels, std::size_t output_length, std::size_t kernel,
    std::size_t stride, std::size_t dilation, std::size_t left_padding,
    EncoderPaddingMode padding_mode, hipStream_t stream) {
  const auto mode = padding_mode == EncoderPaddingMode::kZero
                        ? g::conv::Padding::Zero
                        : (padding_mode == EncoderPaddingMode::kReplicate
                               ? g::conv::Padding::Replicate
                               : g::conv::Padding::Reflect);
  g::conv::Im2Col(input, columns,
                  {1, input_length, input_channels, output_length, 0, kernel,
                   stride, dilation, left_padding},
                  mode, stream);
}

void LaunchElu(float* values, std::size_t elements, hipStream_t stream) {
  g::elementwise::Transform(elements, stream, [=] __device__(size_t i) {
    if (values[i] < 0)
      values[i] = expm1f(values[i]);
  });
}

void LaunchRelu(float* values, std::size_t elements, hipStream_t stream) {
  g::elementwise::Transform(elements, stream, [=] __device__(size_t i) {
    values[i] = fmaxf(0.F, values[i]);
  });
}

void LaunchTanh(float* values, std::size_t elements, hipStream_t stream) {
  g::elementwise::Transform(elements, stream, [=] __device__(size_t i) {
    values[i] = tanhf(values[i]);
  });
}

void LaunchRoundBfloat16(float* values, std::size_t elements,
                         hipStream_t stream) {
  g::activation::RoundInPlace(values, elements, stream);
}

void LaunchExtractChannels(const float* input, float* output, std::size_t rows,
                           std::size_t input_channels,
                           std::size_t channel_offset,
                           std::size_t output_channels, hipStream_t stream) {
  if (rows && output_channels)
    HIP_CHECK(hipMemcpy2DAsync(
        output, output_channels * sizeof(float), input + channel_offset,
        input_channels * sizeof(float), output_channels * sizeof(float), rows,
        hipMemcpyDeviceToDevice, stream));
}

void LaunchInsertChannels(const float* input, float* output, std::size_t rows,
                          std::size_t output_channels,
                          std::size_t channel_offset,
                          std::size_t input_channels, hipStream_t stream) {
  if (rows && input_channels)
    HIP_CHECK(hipMemcpy2DAsync(
        output + channel_offset, output_channels * sizeof(float), input,
        input_channels * sizeof(float), input_channels * sizeof(float), rows,
        hipMemcpyDeviceToDevice, stream));
}

void LaunchChannelMean(const float* input, float* output, std::size_t rows,
                       std::size_t channels, hipStream_t stream) {
  if (channels)
    g::norm::ColumnMoments<g::norm::Moments::Mean>
        <<<channels, 256, 0, stream>>>(input, nullptr, output, rows, channels,
                                       0.F);
}

void LaunchSigmoidMultiplyChannels(float* values, const float* scale,
                                   std::size_t rows, std::size_t channels,
                                   hipStream_t stream) {
  g::elementwise::Transform(rows * channels, stream, [=] __device__(size_t i) {
    values[i] *= g::activation::GatedValue(1.F, scale[i % channels]);
  });
}

void LaunchConcatenateThree(const float* first, const float* second,
                            const float* third, float* output, std::size_t rows,
                            std::size_t channels, hipStream_t stream) {
  g::elementwise::Transform(
      rows * 3 * channels, stream, [=] __device__(size_t i) {
        const size_t group = i / channels % 3, row = i / (3 * channels);
        const float* source =
            group == 0 ? first : (group == 1 ? second : third);
        output[i] = source[row * channels + i % channels];
      });
}

void LaunchAttentiveStatsInput(const float* input, float* output,
                               std::size_t rows, std::size_t channels,
                               float epsilon, hipStream_t stream) {
  if (channels)
    g::norm::ColumnMoments<g::norm::Moments::Augment>
        <<<channels, 256, 0, stream>>>(input, nullptr, output, rows, channels,
                                       epsilon);
}

void LaunchSoftmaxOverRows(float* values, std::size_t rows,
                           std::size_t channels, hipStream_t stream) {
  if (channels)
    g::norm::SoftmaxColumns<256>
        <<<channels, 256, 0, stream>>>(values, rows, channels);
}

void LaunchWeightedStats(const float* input, const float* weights,
                         float* output, std::size_t rows, std::size_t channels,
                         float epsilon, hipStream_t stream) {
  if (channels)
    g::norm::ColumnMoments<g::norm::Moments::Weighted>
        <<<channels, 256, 0, stream>>>(input, weights, output, rows, channels,
                                       epsilon);
}

void LaunchQuantizeCodebook(float* residual, const float* embedding,
                            std::uint32_t* codes, std::size_t frames,
                            std::size_t dimension, std::size_t codebook_size,
                            std::size_t code_groups, std::size_t group_index,
                            bool update_residual, hipStream_t stream) {
  const std::size_t shared = kThreads * (sizeof(float) + sizeof(std::uint32_t));
  hipLaunchKernelGGL(QuantizeCodebookKernel, dim3(frames), dim3(kThreads),
                     shared, stream, residual, embedding, codes, dimension,
                     codebook_size, code_groups, group_index, update_residual);
}

}  // namespace gufo::models::qwen3_tts::hip

#endif
