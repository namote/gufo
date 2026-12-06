#pragma once

#include "src/kernels/rocm/elementwise/transform.hpp"

namespace gufo::hip::conv {

struct TimeShape {
  size_t batch, input_length, input_channels, output_length, output_channels;
  size_t kernel, stride, dilation, padding;
};
enum class Padding { Zero, Replicate, Reflect };

// Both paths read [batch,time,channels]. A transpose scatters one input
// sample over stride-spaced output rows; invert that mapping when gathering.
template<bool Transposed>
__device__ inline int64_t SourceTime(TimeShape shape, size_t time, size_t tap,
                                     Padding mode) {
  const auto left = int64_t(shape.padding);
  const auto offset = int64_t(tap * shape.dilation);
  const auto length = int64_t(shape.input_length);
  int64_t pos;
  if constexpr (Transposed) {
    const int64_t numerator = int64_t(time) + left - offset;
    if (numerator % int64_t(shape.stride))
      return -1;
    pos = numerator / int64_t(shape.stride);
  } else {
    pos = int64_t(time * shape.stride) + offset - left;
  }
  if (pos >= 0 && pos < length)
    return pos;
  if (mode == Padding::Zero || !length)
    return -1;
  if (mode == Padding::Replicate || length == 1)
    return pos < 0 ? 0 : length - 1;
  const int64_t period = 2 * (length - 1);
  pos %= period;
  if (pos < 0)
    pos += period;
  return pos < length ? pos : period - pos;
}

inline void Im2Col(const float* input, float* columns, TimeShape shape,
                   Padding mode, hipStream_t stream, bool transposed = false) {
  const auto launch = [&]<bool Transposed> {
    elementwise::Transform(
        shape.batch * shape.output_length * shape.input_channels * shape.kernel,
        stream, [=] __device__(size_t i) {
          const auto tap = i % shape.kernel, index = i / shape.kernel;
          const auto channel = index % shape.input_channels,
                     row = index / shape.input_channels;
          const auto pos = SourceTime<Transposed>(
              shape, row % shape.output_length, tap, mode);
          columns[i] =
              pos < 0
                  ? 0.F
                  : input[((row / shape.output_length) * shape.input_length +
                           pos) *
                              shape.input_channels +
                          channel];
        });
  };
  if (transposed)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
}

// One temporal filter per channel, or a single broadcast FIR when the
// weight stride is zero. The epilogue can apply channel bias or activation.
template<bool Transposed, class Finish>
void FilterChannels(const float* input, const float* weights, float* output,
                    TimeShape shape, Padding padding, size_t weight_stride,
                    float gain, hipStream_t stream, Finish finish,
                    const float* bias = nullptr) {
  elementwise::Transform(
      shape.batch * shape.output_length * shape.output_channels, stream,
      [=] __device__(size_t i) {
        const size_t ch = i % shape.output_channels,
                     row = i / shape.output_channels,
                     batch = row / shape.output_length;
        float sum = bias ? bias[ch] : 0.F;
        for (size_t tap = 0; tap < shape.kernel; ++tap) {
          const auto source = SourceTime<Transposed>(
              shape, row % shape.output_length, tap, padding);
          if (source >= 0)
            sum = fmaf(input[(batch * shape.input_length + source) *
                                 shape.input_channels +
                             ch],
                       gain * weights[ch * weight_stride + tap], sum);
        }
        output[i] = finish(ch, sum);
      });
}
inline void Convolve(const float* input, const float* weights,
                     const float* bias, float* output, TimeShape shape,
                     hipStream_t stream, bool transposed = false,
                     bool depthwise = false) {
  const auto launch = [&]<bool Transposed> {
    elementwise::Transform(
        shape.batch * shape.output_length * shape.output_channels, stream,
        [=] __device__(size_t i) {
          const auto out = i % shape.output_channels,
                     row = i / shape.output_channels;
          const auto batch = row / shape.output_length,
                     time = row % shape.output_length;
          float sum = bias ? bias[out] : 0.F;

          for (size_t channel = 0; channel < shape.input_channels; ++channel) {
            const size_t filter = Transposed
                                      ? channel * shape.output_channels + out
                                      : out * shape.input_channels + channel;
            for (size_t tap = 0; tap < shape.kernel; ++tap) {
              const auto pos =
                  SourceTime<Transposed>(shape, time, tap, Padding::Zero);
              if (pos >= 0)
                sum = fmaf(input[(batch * shape.input_length + pos) *
                                     shape.input_channels +
                                 channel],
                           weights[filter * shape.kernel + tap], sum);
            }
          }
          output[i] = sum;
        });
  };
  if (transposed)
    launch.template operator()<true>();
  else if (depthwise)
    FilterChannels<false>(
        input, weights, output, shape, Padding::Zero, shape.kernel, 1.F, stream,
        [] __device__(size_t, float sum) { return sum; }, bias);
  else
    launch.template operator()<false>();
}
}  // namespace gufo::hip::conv
