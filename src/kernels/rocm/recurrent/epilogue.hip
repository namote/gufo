#include <hip/hip_fp16.h>

#include <stdexcept>

#include "src/core/hip/detail/hadamard.hpp"
#include "src/kernels/rocm/gemm/half_fragments.hpp"
#include "src/kernels/rocm/recurrent/epilogue.hpp"
#include "src/kernels/rocm/recurrent/head_gate.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::recurrent {
namespace {
// One wave owns a head, keeping four F32 channels per lane through the RMS,
// SiLU gate and optional 128-channel Hadamard transform. Q8 output owns a
// complete quantization block per wave and channel group.
constexpr unsigned kWave = 32;
constexpr unsigned kValues = hadamard::kSegment / kWave;
template<HeadOutput Format>
__global__ void GatedHeads(const float* raw, const float* weight,
                           const float* gate, void* output, std::size_t rows,
                           std::size_t row_stride, unsigned heads,
                           unsigned width, const std::uint32_t* signs,
                           HeadGate math) {
  const auto head =
      std::size_t{blockIdx.x} * (blockDim.x / kWave) + threadIdx.x / kWave;
  if (head >= rows * heads)
    return;
  const unsigned lane = threadIdx.x % kWave, h = head % heads;
  const auto t = head / heads, base = t * row_stride + h * width;
  float values[kValues];
  GatedHeadValues(values, raw + base,
                  weight ? weight + h * math.weight_stride : nullptr,
                  gate ? gate + t * math.gate_stride + h * width : nullptr,
                  width, lane, math.epsilon, math.activation, true, math.order);
  const auto dest = t * math.output_stride + h * width;
  if (signs)
    hadamard::RotateSegmentStrided<kValues>(
        values, signs + h * hadamard::kSignWordsPerSegment, lane);
#pragma unroll
  for (unsigned j = 0; j < kValues; ++j) {
    const auto c = j * kWave + lane;
    if (c >= width)
      break;
    if constexpr (Format == HeadOutput::kTiledQ8) {
      const auto sample = QuantizeQ8WaveLane(values[j]);
      StoreQ8ActLane<true>(output, rows, row_stride / kWave, t,
                           (h * width + c) / kWave, lane, sample.scale,
                           sample.code);
    } else if constexpr (Format == HeadOutput::kHalf)
      static_cast<__half*>(output)[dest + c] = __float2half_rn(values[j]);
    else if constexpr (Format == HeadOutput::kHalfFragments)
      static_cast<__half*>(output)[HalfFragmentOffset(
          t, h * width + c, math.output_stride)] = __float2half_rn(values[j]);
    else
      static_cast<float*>(output)[dest + c] = values[j];
  }
}
}  // namespace

void StoreGatedHeads(const float* raw, const float* weight, const float* gate,
                     void* output, std::size_t rows, std::size_t row_stride,
                     unsigned heads, unsigned width, HeadOutput format,
                     const std::uint32_t* signs, hipStream_t stream,
                     HeadGate math) {
  if (!rows || !heads || !width)
    return;
  if (width > kValues * kWave || (signs && width != hadamard::kSegment) ||
      (format == HeadOutput::kTiledQ8 &&
       !IsFusedSSMEpilogueQuantizeQ8_1Supported(width, row_stride)))
    throw std::invalid_argument("unsupported recurrent gate output geometry");
  if (!math.gate_stride)
    math.gate_stride = row_stride;
  if (!math.output_stride)
    math.output_stride = row_stride;
  const auto launch = [&]<HeadOutput F>() {
    GatedHeads<F><<<(rows * heads + 7) / 8, 8 * kWave, 0, stream>>>(
        raw, weight, gate, output, rows, row_stride, heads, width, signs, math);
  };
  switch (format) {
    case HeadOutput::kFloat:
      launch.template operator()<HeadOutput::kFloat>();
      break;
    case HeadOutput::kHalf:
      launch.template operator()<HeadOutput::kHalf>();
      break;
    case HeadOutput::kHalfFragments:
      launch.template operator()<HeadOutput::kHalfFragments>();
      break;
    case HeadOutput::kTiledQ8:
      launch.template operator()<HeadOutput::kTiledQ8>();
      LaunchZeroQ8ActTail<true>(output, rows, row_stride, stream);
      break;
  }
}
const void* HeadGateCodeObject() noexcept {
  return reinterpret_cast<const void*>(GatedHeads<HeadOutput::kFloat>);
}
}  // namespace gufo::hip::recurrent

namespace gufo::hip {
bool IsFusedSSMEpilogueQuantizeQ8_1Supported(std::uint32_t width,
                                             std::size_t row_stride) noexcept {
  return width && width <= hadamard::kSegment && width % 32 == 0 &&
         row_stride % 32 == 0;
}
void LaunchBatchedFusedSSMPostNormGateQuantizeQ8_1(
    const float* raw, const float* weight, const float* gate, void* output,
    std::size_t rows, std::size_t row_stride, std::uint32_t heads,
    std::uint32_t width, hipStream_t stream, const std::uint32_t* signs) {
  recurrent::StoreGatedHeads(raw, weight, gate, output, rows, row_stride, heads,
                             width, recurrent::HeadOutput::kTiledQ8, signs,
                             stream);
}
}  // namespace gufo::hip
