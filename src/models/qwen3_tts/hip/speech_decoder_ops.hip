#include "src/models/qwen3_tts/hip/speech_decoder_ops.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "src/kernels/rocm/activation/functions.hpp"
#include "src/kernels/rocm/activation/snake.hpp"
#include "src/kernels/rocm/activation/swiglu.hpp"
#include "src/kernels/rocm/attention/rotate_heads.hpp"
#include "src/kernels/rocm/attention/rounded_rows.hpp"
#include "src/kernels/rocm/convolution/time.hpp"
#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/elementwise/transform.hpp"
#include "src/kernels/rocm/elementwise/transpose.hpp"
#include "src/kernels/rocm/norm/affine.hpp"

namespace gufo::models::qwen3_tts::hip {
namespace g = ::gufo::hip;
namespace {

constexpr float kCodebookEpsilon = 1.0e-5F;

}  // namespace

void LaunchDecodeCodebook(const std::uint32_t* codes, std::uint32_t code_groups,
                          std::uint32_t group_index, const float* embedding_sum,
                          const float* cluster_usage, float* output,
                          std::size_t frames, std::size_t dimension,
                          bool initialize, hipStream_t stream) {
  g::elementwise::Transform(
      frames * dimension, stream, [=] __device__(size_t i) {
        const auto id = codes[i / dimension * code_groups + group_index];
        const float v = embedding_sum[size_t(id) * dimension + i % dimension] /
                        fmaxf(cluster_usage[id], kCodebookEpsilon);
        output[i] = initialize ? v : output[i] + v;
      });
}

void LaunchAdd(const float* left, const float* right, float* output,
               std::size_t elements, hipStream_t stream) {
  g::elementwise::Add(left, right, output, elements, stream);
}

void LaunchAddBias(float* values, const float* bias, std::size_t rows,
                   std::size_t columns, hipStream_t stream) {
  g::elementwise::Transform(rows * columns, stream, [=] __device__(size_t i) {
    values[i] += bias[i % columns];
  });
}

void LaunchAddScaledChannels(float* residual, const float* update,
                             const float* scale, std::size_t rows,
                             std::size_t columns, hipStream_t stream) {
  g::elementwise::Transform(rows * columns, stream, [=] __device__(size_t i) {
    residual[i] = fmaf(update[i], scale[i % columns], residual[i]);
  });
}

void LaunchRmsNorm(const float* input, const float* weight, float* output,
                   std::size_t rows, std::size_t columns, float epsilon,
                   hipStream_t stream) {
  g::norm::AffineRows(
      rows, columns, epsilon, false, stream,
      [=] __device__(size_t r, size_t c) { return input[r * columns + c]; },
      [=] __device__(size_t r, size_t c, float unit) {
        output[r * columns + c] = unit * weight[c];
      });
}

void LaunchLayerNorm(const float* input, const float* weight, const float* bias,
                     float* output, std::size_t rows, std::size_t columns,
                     float epsilon, hipStream_t stream) {
  g::norm::AffineRows(
      rows, columns, epsilon, true, stream,
      [=] __device__(size_t r, size_t c) { return input[r * columns + c]; },
      [=] __device__(size_t r, size_t c, float unit) {
        output[r * columns + c] = unit * weight[c] + bias[c];
      });
}

void LaunchRope(float* query, float* key, std::size_t frames, std::size_t heads,
                std::size_t head_dimension, float rope_theta,
                hipStream_t stream, std::size_t start_position) {
  g::attention::RotateHeads(query, key, frames, heads, heads, head_dimension,
                            head_dimension, start_position, nullptr, rope_theta,
                            stream, nullptr);
}

void LaunchSlidingCausalAttention(const float* query, const float* key,
                                  const float* value, float* output,
                                  std::size_t frames, std::size_t heads,
                                  std::size_t head_dimension,
                                  std::size_t sliding_window,
                                  hipStream_t stream, std::size_t query_offset,
                                  std::size_t key_frames) {
  if (key_frames && query_offset >= key_frames)
    return;
  const auto count = key_frames
                         ? std::min(frames, key_frames - query_offset)
                         : (query_offset < frames ? frames - query_offset : 0);
  const g::attention::CausalWindow map{query,
                                       key,
                                       value,
                                       output,
                                       unsigned(heads),
                                       unsigned(head_dimension),
                                       unsigned(query_offset),
                                       unsigned(sliding_window)};
  if (head_dimension == 64)
    g::attention::LaunchPerQuery<64>(map, count, heads, 1, stream);
  else if (head_dimension == 128)
    g::attention::LaunchPerQuery<128>(map, count, heads, 1, stream);
  else
    g::attention::LaunchPerQuery<0>(map, count, heads, 1, stream,
                                    head_dimension);
}

void LaunchSwiGlu(const float* gate, const float* up, float* output,
                  std::size_t elements, hipStream_t stream) {
  g::activation::SwiGlu(gate, up, output, nullptr, 1, elements, elements,
                        stream);
}

void LaunchGelu(float* values, std::size_t elements, hipStream_t stream) {
  g::elementwise::Transform(elements, stream, [=] __device__(size_t i) {
    values[i] = g::activation::GeluErf(values[i]);
  });
}

void LaunchSnakeBeta(const float* input, const float* alpha, const float* beta,
                     float* output, std::size_t rows, std::size_t columns,
                     hipStream_t stream) {
  g::elementwise::Transform(rows * columns, stream, [=] __device__(size_t i) {
    const auto c = i % columns;
    output[i] = g::activation::SnakeBeta(input[i], expf(alpha[c]),
                                         expf(beta[c]), 1.e-9F);
  });
}

void LaunchCausalConv1dIm2Col(const float* input, float* columns,
                              std::size_t input_length,
                              std::size_t input_channels,
                              std::size_t output_length, std::size_t kernel,
                              std::size_t dilation, hipStream_t stream) {
  g::conv::Im2Col(input, columns,
                  {1, input_length, input_channels, output_length, 0, kernel, 1,
                   dilation, (kernel - 1) * dilation},
                  g::conv::Padding::Zero, stream);
}

void LaunchCausalDepthwiseConv1d(const float* input, const float* weight,
                                 const float* bias, float* output,
                                 std::size_t length, std::size_t channels,
                                 std::size_t kernel, std::size_t dilation,
                                 hipStream_t stream) {
  g::conv::Convolve(input, weight, bias, output,
                    {1, length, channels, length, channels, kernel, 1, dilation,
                     (kernel - 1) * dilation},
                    stream, false, true);
}

void LaunchTransposeConvWeight(const float* source, float* target,
                               std::size_t input_channels,
                               std::size_t output_channels, std::size_t kernel,
                               hipStream_t stream) {
  const auto col = output_channels * kernel;
  if (input_channels && col)
    g::elementwise::
        TransposeKernel<<<dim3((col + 31) / 32, (input_channels + 31) / 32),
                          dim3(32, 8), 0, stream>>>(source, target,
                                                    input_channels, col);
}

void LaunchAssembleCausalConvTranspose1d(const float* expanded,
                                         const float* bias, float* output,
                                         std::size_t input_length,
                                         std::size_t output_length,
                                         std::size_t output_channels,
                                         std::size_t kernel, std::size_t stride,
                                         hipStream_t stream) {
  const g::conv::TimeShape shape{1,
                                 input_length,
                                 output_channels,
                                 output_length,
                                 output_channels,
                                 kernel,
                                 stride,
                                 1,
                                 0};
  g::elementwise::Transform(
      output_length * output_channels, stream, [=] __device__(size_t i) {
        const size_t c = i % output_channels;
        float v = bias ? bias[c] : 0.F;
        for (size_t tap = 0; tap < kernel; ++tap) {
          const auto t = g::conv::SourceTime<true>(shape, i / output_channels,
                                                   tap, g::conv::Padding::Zero);
          if (t >= 0)
            v += expanded[(size_t(t) * output_channels + c) * kernel + tap];
        }
        output[i] = v;
      });
}

void LaunchClamp(float* values, std::size_t elements, float minimum,
                 float maximum, hipStream_t stream) {
  g::elementwise::Transform(elements, stream, [=] __device__(size_t i) {
    values[i] = fminf(maximum, fmaxf(minimum, values[i]));
  });
}

}  // namespace gufo::models::qwen3_tts::hip

#endif
