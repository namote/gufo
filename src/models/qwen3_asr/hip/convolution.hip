#include <stdexcept>

#include "src/kernels/rocm/convolution/spatial.hpp"
#include "src/kernels/rocm/gemm/packed_projection.hpp"
#include "src/models/qwen3_asr/hip/audio_ops.hpp"
namespace gufo::models::qwen3_asr::hip {
void LaunchPackConvolutionWeights(const void* input, void* output,
                                  hipStream_t stream) {
  ::gufo::hip::gemm::PackRows16(static_cast<const uint16_t*>(input),
                                static_cast<uint16_t*>(output), 480, 480 * 9,
                                stream);
}

void LaunchConvolution3x3(const void* input, const void* weight, void* output,
                          std::size_t chunks, std::size_t input_channels,
                          std::size_t height, std::size_t width,
                          hipStream_t stream) {
  if ((input_channels != 1 && input_channels != 480) || !height || !width)
    throw std::invalid_argument("unsupported Qwen3-ASR convolution shape");
  const auto [shape, out_height] = ::gufo::hip::convolution::Subsample3x3(
      static_cast<int>(height), static_cast<int>(width),
      static_cast<int>(input_channels));
  ::gufo::hip::convolution::Convolve3<true>(
      input, weight, nullptr, output, shape, out_height, 480, chunks,
      input_channels != 1, input_channels == 1 ? 0 : 128, stream);
}
}  // namespace gufo::models::qwen3_asr::hip
