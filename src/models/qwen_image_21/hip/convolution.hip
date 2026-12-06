#include "src/kernels/rocm/convolution/spatial.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"
namespace gufo::models::qwen_image_21::hip {
namespace spatial = ::gufo::hip::convolution;
bool Convolve3Shape(int channels, int output_channels) {
  return channels > 0 && channels % 16 == 0 && output_channels > 0;
}

bool Convolve3(const std::uint16_t* input, const std::uint16_t* weights,
               const std::uint16_t* bias, std::uint16_t* output, int height,
               int width, int channels, int output_channels, hipStream_t stream,
               int stride, int padding, int upscale) {
  if (!Convolve3Shape(channels, output_channels) || height < 1 || width < 1 ||
      (padding != 1 && padding != 0 && padding != -1) ||
      !((stride == 1 && (upscale == 1 || upscale == 2)) ||
        (stride == 2 && upscale == 1)))
    return false;
  const int total_padding = padding == -1 ? 1 : 2 * padding;
  const int out_height = (height * upscale + total_padding - 3) / stride + 1;
  const int out_width = (width * upscale + total_padding - 3) / stride + 1;
  if (out_height < 1 || out_width < 1)
    return false;
  spatial::Convolve3<false>(input, weights, bias, output,
                            {height, width, channels, 3, stride,
                             std::max(0, padding), upscale, out_width},
                            out_height, output_channels, 1, true, 0, stream);
  return true;
}
bool ExpandConvolution3(const uint16_t* input, uint16_t* output, int height,
                        int width, int channels, int stride, int padding,
                        int upscale, int output_width, int start, int count,
                        hipStream_t stream) {
  if (!input || !output || channels <= 0 || stride <= 0 || upscale <= 0 ||
      output_width <= 0 || count <= 0)
    return false;
  const size_t n = size_t(count) * channels * 9;
  spatial::Expand<<<(n + 255) / 256, 256, 0, stream>>>(
      input, output,
      spatial::Spatial{height, width, channels, 3, stride, padding, upscale,
                       output_width},
      start, count);
  return true;
}
}  // namespace gufo::models::qwen_image_21::hip
