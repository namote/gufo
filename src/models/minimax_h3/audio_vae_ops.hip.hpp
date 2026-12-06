#ifndef GUFO_MODELS_MINIMAX_H3_AUDIO_VAE_OPS_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_AUDIO_VAE_OPS_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/activation/snake.hpp"
#include "src/kernels/rocm/convolution/time.hpp"
#include "src/kernels/rocm/elementwise/affine_tile.hpp"
#include "src/kernels/rocm/norm/affine.hpp"
#include "src/models/minimax_h3/audio_vae.hpp"

namespace gufo::minimax_h3::audio_vae_ops {

inline void LaunchPrepareLatent(const float* normalized, const float* mean,
                                const float* deviation, float* output,
                                std::uint32_t length, hipStream_t stream) {
  ::gufo::hip::elementwise::AffineTile(
      normalized, deviation, mean, output, kH3AudioVaeStereoChannels, 1, length,
      kH3AudioVaeLatentChannels, 0, 0, 0, kH3AudioVaeStereoChannels, 1, length,
      stream);
}

inline void LaunchWeightNorm(const float* vector, const float* magnitude,
                             float* output, std::uint32_t outer,
                             std::uint32_t inner, hipStream_t stream) {
  ::gufo::hip::norm::AffineRows(
      outer, inner, 0.F, false, stream,
      [=] __device__(size_t r, size_t c) { return vector[r * inner + c]; },
      [=] __device__(size_t r, size_t c, float v) {
        output[r * inner + c] = v * (magnitude[r] / sqrtf(float(inner)));
      });
}

inline void LaunchWeightNormTranspose(const float* vector,
                                      const float* magnitude, float* output,
                                      std::uint32_t input_channels,
                                      std::uint32_t output_channels,
                                      std::uint32_t kernel,
                                      hipStream_t stream) {
  const size_t inner = size_t(output_channels) * kernel;
  ::gufo::hip::norm::AffineRows(
      input_channels, inner, 0.F, false, stream,
      [=] __device__(size_t r, size_t c) { return vector[r * inner + c]; },
      [=] __device__(size_t r, size_t c, float v) {
        output[((c / kernel) * input_channels + r) * kernel + c % kernel] =
            v * (magnitude[r] / sqrtf(float(inner)));
      });
}

inline void LaunchConv1dIm2Col(const float* input, float* columns,
                               std::uint32_t batch, std::uint32_t input_length,
                               std::uint32_t input_channels,
                               std::uint32_t output_length,
                               std::uint32_t kernel, std::uint32_t padding,
                               std::uint32_t dilation, hipStream_t stream) {
  ::gufo::hip::conv::Im2Col(input, columns,
                            {batch, input_length, input_channels, output_length,
                             input_channels, kernel, 1, dilation, padding},
                            ::gufo::hip::conv::Padding::Zero, stream, false);
}

inline void LaunchConvTranspose1dIm2Col(
    const float* input, float* columns, std::uint32_t batch,
    std::uint32_t input_length, std::uint32_t input_channels,
    std::uint32_t output_length, std::uint32_t kernel, std::uint32_t stride,
    std::uint32_t padding, hipStream_t stream) {
  ::gufo::hip::conv::Im2Col(input, columns,
                            {batch, input_length, input_channels, output_length,
                             input_channels, kernel, stride, 1, padding},
                            ::gufo::hip::conv::Padding::Zero, stream, true);
}

inline void LaunchAddConvBias(float* output, const float* bias,
                              std::size_t rows, std::uint32_t columns,
                              hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      rows * columns, stream,
      [=] __device__(size_t i) { output[i] += bias[i % columns]; });
}

inline void LaunchConv1d(const float* input, const float* weight,
                         const float* bias, float* output, std::uint32_t batch,
                         std::uint32_t input_length,
                         std::uint32_t input_channels,
                         std::uint32_t output_length,
                         std::uint32_t output_channels, std::uint32_t kernel,
                         std::uint32_t padding, std::uint32_t dilation,
                         hipStream_t stream) {
  ::gufo::hip::conv::Convolve(
      input, weight, bias, output,
      {batch, input_length, input_channels, output_length, output_channels,
       kernel, 1, dilation, padding},
      stream, false);
}

inline void LaunchConvTranspose1d(
    const float* input, const float* weight, const float* bias, float* output,
    std::uint32_t batch, std::uint32_t input_length,
    std::uint32_t input_channels, std::uint32_t output_length,
    std::uint32_t output_channels, std::uint32_t kernel, std::uint32_t stride,
    std::uint32_t padding, hipStream_t stream) {
  ::gufo::hip::conv::Convolve(
      input, weight, bias, output,
      {batch, input_length, input_channels, output_length, output_channels,
       kernel, stride, 1, padding},
      stream, true);
}

inline void LaunchAliasFreeSnakeUpsample(
    const float* input, const float* alpha_log, const float* beta_log,
    const float* upsample_filter, float* activated, unsigned batch,
    unsigned length, unsigned channels, hipStream_t stream) {
  ::gufo::hip::conv::FilterChannels<true>(
      input, upsample_filter, activated,
      {batch, length, channels, length * 2U, channels, 12, 2, 1, 5},
      ::gufo::hip::conv::Padding::Replicate, 0, 2.F, stream,
      [=] __device__(size_t ch, float filtered) {
        return ::gufo::hip::activation::SnakeBeta(filtered, expf(alpha_log[ch]),
                                                  expf(beta_log[ch]), 1e-9F);
      });
}
inline void LaunchAliasFreeSnakeDownsample(const float* activated,
                                           const float* filter, float* output,
                                           unsigned batch, unsigned length,
                                           unsigned channels,
                                           hipStream_t stream) {
  ::gufo::hip::conv::FilterChannels<false>(
      activated, filter, output,
      {batch, length * 2U, channels, length, channels, 12, 2, 1, 5},
      ::gufo::hip::conv::Padding::Replicate, 0, 1.F, stream,
      [] __device__(size_t, float filtered) { return filtered; });
}

inline void LaunchAddScaled(const float* left, const float* right,
                            float* output, std::size_t elements,
                            float left_scale, float right_scale,
                            hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      elements, stream, [=] __device__(size_t i) {
        output[i] = left[i] * left_scale + right[i] * right_scale;
      });
}

inline void LaunchClipAndReorder(const float* input, float* channel_major,
                                 std::uint32_t samples, hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(kH3AudioVaeStereoChannels) * samples, stream,
      [=] __device__(size_t i) {
        channel_major[i] = fminf(1.F, fmaxf(-1.F, input[i]));
      });
}

}  // namespace gufo::minimax_h3::audio_vae_ops

#endif  // GUFO_MODELS_MINIMAX_H3_AUDIO_VAE_OPS_HIP_HPP_
