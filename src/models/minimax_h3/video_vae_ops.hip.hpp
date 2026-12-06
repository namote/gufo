#ifndef GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_OPS_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_OPS_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/attention/normalize_head.hpp"
#include "src/kernels/rocm/attention/strided_blas.hpp"
#include "src/kernels/rocm/elementwise/affine_tile.hpp"
#include "src/kernels/rocm/elementwise/transform.hpp"
#include "src/kernels/rocm/norm/affine.hpp"

namespace gufo::minimax_h3::video_vae_ops {

inline void LaunchAddBias(float* values, const float* bias, std::uint32_t rows,
                          std::uint32_t width, hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * width, stream,
      [=] __device__(size_t i) { values[i] += bias[i % width]; });
}

inline void LaunchPrepareTile(
    const float* normalized, const float* mean, const float* deviation,
    float* rows, std::uint32_t latent_time, std::uint32_t latent_height,
    std::uint32_t latent_width, std::uint32_t start_time, std::uint32_t start_y,
    std::uint32_t start_x, std::uint32_t tile_time, std::uint32_t tile_height,
    std::uint32_t tile_width, std::uint32_t channels, hipStream_t stream) {
  ::gufo::hip::elementwise::AffineTile(
      normalized, deviation, mean, rows, latent_time, latent_height,
      latent_width, channels, start_time, start_y, start_x, tile_time,
      tile_height, tile_width, stream);
}

inline void LaunchRope(float* cosine, float* sine, unsigned patches,
                       unsigned sequence, unsigned tile_time,
                       unsigned tile_height, unsigned tile_width,
                       hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(sequence) * 24, stream, [=] __device__(size_t i) {
        const unsigned row = i / 24, frequency = i % 24, axis = frequency / 8;
        if (row >= patches) {
          cosine[i] = 1.F;
          sine[i] = 0.F;
          return;
        }
        const unsigned coordinate =
            axis == 0 ? row / (tile_width * tile_height)
                      : (axis == 1 ? row / tile_width % tile_height
                                   : row % tile_width);
        const unsigned extent =
            axis == 0 ? tile_time : (axis == 1 ? tile_height : tile_width);
        const float centered =
            2.F * ((float(coordinate) + .5F) / float(extent)) - 1.F;
        constexpr float two_pi = 6.28318530717958647692F;
        const auto phase = ::gufo::hip::attention::CoordinatePhase(
            100.F, 16, frequency % 8, centered * two_pi);
        cosine[i] = phase.cosine;
        sine[i] = phase.sine;
      });
}

inline void LaunchRmsNorm(const float* input, const float* weight,
                          float* output, std::uint32_t rows,
                          std::uint32_t width, float epsilon,
                          hipStream_t stream) {
  ::gufo::hip::norm::RmsRows(input, width, weight, output, width, width, rows,
                             epsilon, stream);
}

inline void LaunchLayerNorm(const float* input, const float* weight,
                            const float* bias, float* output,
                            std::uint32_t rows, std::uint32_t width,
                            float epsilon, hipStream_t stream) {
  ::gufo::hip::norm::AffineRows(
      rows, width, epsilon, true, stream,
      [=] __device__(size_t r, size_t c) { return input[r * width + c]; },
      [=] __device__(size_t r, size_t c, float v) {
        output[r * width + c] = v * weight[c] + bias[c];
      });
}

inline void LaunchVideoQkvRope(const float* qkv, const float* bias,
                               const float* cosine, const float* sine,
                               float* query, float* key, float* value,
                               std::uint32_t rows, std::uint32_t heads,
                               std::uint32_t head_dimension,
                               std::uint32_t rope_half, float epsilon,
                               hipStream_t stream) {
  ::gufo::hip::attention::NormalizeQkvHeads<float>(
      {qkv, bias, nullptr, nullptr, cosine, sine, query, key, value, rows,
       heads, head_dimension, rope_half, epsilon, false},
      stream);
}

inline void LaunchSoftmaxScoresInPlace(float* scores, std::uint32_t rows,
                                       std::uint32_t heads,
                                       hipStream_t stream) {
  if (rows && heads)
    ::gufo::hip::attention::SoftmaxRows(scores, scores, rows, 1.F, rows, heads,
                                        0, nullptr, stream);
}

inline void LaunchSwiGlu(const float* fused, const float* bias, float* output,
                         std::uint32_t rows, std::uint32_t width,
                         hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * width, stream, [=] __device__(size_t i) {
        const size_t c = i % width, g = (i / width) * 2 * width + c;
        const float x = fused[g] + bias[c];
        output[i] = ::gufo::hip::activation::GatedValue(x, x) *
                    (fused[g + width] + bias[width + c]);
      });
}

inline void LaunchScaleAdd(float* residual, const float* branch,
                           const float* bias, const float* scale,
                           std::uint32_t rows, std::uint32_t width,
                           hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * width, stream, [=] __device__(size_t i) {
        const size_t c = i % width;
        residual[i] = fmaf(branch[i] + bias[c], scale[c], residual[i]);
      });
}

static __global__ void UnpackRgbKernel(const float* projected,
                                       const std::int32_t* frames, float* rgb,
                                       std::uint32_t frame_count,
                                       std::uint32_t tile_height,
                                       std::uint32_t tile_width,
                                       std::uint32_t output_frames) {
  const std::size_t elements = static_cast<std::size_t>(frame_count) *
                               tile_height * 16U * tile_width * 16U * 3U;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const std::uint32_t channel = index % 3U;
  std::size_t remaining = index / 3U;
  const std::uint32_t x = remaining % (tile_width * 16U);
  remaining /= tile_width * 16U;
  const std::uint32_t y = remaining % (tile_height * 16U);
  const std::uint32_t selected = remaining / (tile_height * 16U);
  const std::uint32_t frame = static_cast<std::uint32_t>(frames[selected]);
  if (frame >= output_frames) {
    return;
  }
  std::uint32_t decoded_time = frame + 3U;
  if (output_frames == 22U && frame >= 17U) {
    decoded_time += 3U;
  }
  const std::uint32_t patch_time = decoded_time / 4U;
  const std::uint32_t within_time = decoded_time % 4U;
  const std::uint32_t patch_y = y / 16U;
  const std::uint32_t within_y = y % 16U;
  const std::uint32_t patch_x = x / 16U;
  const std::uint32_t within_x = x % 16U;
  const std::size_t patch =
      (static_cast<std::size_t>(patch_time) * tile_height + patch_y) *
          tile_width +
      patch_x;
  const std::size_t component =
      (((static_cast<std::size_t>(channel) * 4U + within_time) * 16U +
        within_y) *
           16U +
       within_x);
  constexpr float kMean[3] = {0.485F, 0.456F, 0.406F};
  constexpr float kDeviation[3] = {0.229F, 0.224F, 0.225F};
  const float value = fmaf(projected[patch * 3072U + component],
                           kDeviation[channel], kMean[channel]);
  rgb[index] = fminf(1.0F, fmaxf(0.0F, value));
}

inline void LaunchUnpackRgb(const float* projected, const std::int32_t* frames,
                            float* rgb, std::uint32_t frame_count,
                            std::uint32_t tile_height, std::uint32_t tile_width,
                            std::uint32_t output_frames, hipStream_t stream) {
  const std::size_t elements = static_cast<std::size_t>(frame_count) *
                               tile_height * 16U * tile_width * 16U * 3U;
  constexpr std::size_t kThreads = 256;
  hipLaunchKernelGGL(UnpackRgbKernel,
                     dim3((elements + kThreads - 1U) / kThreads),
                     dim3(kThreads), 0, stream, projected, frames, rgb,
                     frame_count, tile_height, tile_width, output_frames);
}

}  // namespace gufo::minimax_h3::video_vae_ops

#endif  // GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_OPS_HIP_HPP_
