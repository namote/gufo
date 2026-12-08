#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/ggml/sketch.hpp"

namespace gufo::hip::ggml {
namespace {
constexpr unsigned kSketchThreads = 256;

__device__ int SketchCode(float value, float scale) {
  return min(3, max(0, int(floorf(value / scale + 2))));
}

__device__ float SketchError(const float (&values)[32], float scale) {
  float error = 0;
  for (float x : values) {
    // The fit ranks F32 reconstruction errors at adjacent scale bins.
    const float delta = __fmul_rn(SketchCode(x, scale) - 1.5F, scale) - x;
    error += __fmul_rn(delta, delta);
  }
  return error;
}

// For each group, fit four symmetric levels by least squares on the RMS
// scale grid. Store the closest row-relative log2 scale and interleave its
// 32 two-bit codes in the same two words consumed by SketchScores.
__global__ void EncodeSketchGroups(const void* weights, SketchGroup* codes,
                                   std::uint8_t* scales, float* row_scales,
                                   unsigned groups) {
  const auto row = blockIdx.x;
  const auto column = threadIdx.x;
  const auto group = std::size_t(row) * groups + column;
  float values[32], rms2 = 0, fitted = 0, error = INFINITY;
  if (column < groups) {
    for (unsigned h = 0; h < 2; ++h) {
      QuantSub16 part;
      DecodeQuantSub16(core::GgmlType::kQ4_K, weights, 2 * group + h, part);
      for (unsigned i = 0; i < 16; ++i) {
        const float x = __fmul_rn(part.scale, part.q[i]) - part.offset;
        values[16 * h + i] = x;
        rms2 += __fmul_rn(x, x);
      }
    }
    const float rms = sqrtf(rms2 / 32);
    for (int i = 0; i <= 16 && rms > 0; ++i) {
      const float scale = rms * (0.6F + __fmul_rn(0.05F, i));
      const float cost = SketchError(values, scale);
      if (cost < error) {
        error = cost;
        fitted = scale;
      }
    }
  }
  __shared__ float waves[kSketchThreads / 32];
  const float maximum = attention::BlockMax(fitted, waves);
  if (column >= groups)
    return;
  if (column == 0)
    row_scales[row] = maximum;
  int exponent = 255;
  SketchGroup packed{};
  if (fitted > 0) {
    const int low =
        min(255, max(0, int(floorf(-16 * log2f(fitted / maximum)))));
    const int high = min(low + 1, 255);
    const float lo_scale = maximum * exp2f(-float(low) / 16),
                hi_scale = maximum * exp2f(-float(high) / 16);
    exponent = SketchError(values, lo_scale) <= SketchError(values, hi_scale)
                   ? low
                   : high;
    const float scale = exponent == low ? lo_scale : hi_scale;
    for (unsigned i = 0; i < 32; ++i)
      packed.words[i / 16] |= unsigned(SketchCode(values[i], scale))
                              << (8 * (i % 4) + 2 * ((i % 16) / 4));
  }
  codes[group] = packed;
  scales[group] = static_cast<std::uint8_t>(exponent);
}

__global__ __launch_bounds__(kSketchThreads) void SketchScores(
    const SketchGroup* codes, const std::uint8_t* scales,
    const float* row_scales, const float* x, float* scores, unsigned* maximum,
    unsigned rows, unsigned k) {
  const unsigned lane = threadIdx.x % 32, groups = k / 32;
  const unsigned row = blockIdx.x * (kSketchThreads / 32) + threadIdx.x / 32;
  const auto first = std::size_t(row) * groups;
  const auto* packed = reinterpret_cast<const std::uint8_t*>(codes);
  float sum = 0;
  // Each lane owns the four codes stored in one byte of a K32 group.
  for (unsigned g = lane / 8; row < rows && g < groups; g += 4) {
    const unsigned word = packed[sizeof(SketchGroup) * (first + g) + lane % 8];
    const float scale = row_scales[row] * exp2f(-float(scales[first + g]) / 16);
    const auto* values = x + 32 * g + 16 * ((lane % 8) / 4) + lane % 4;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      sum = fmaf((float((word >> (2 * j)) & 3) - 1.5F) * scale, values[4 * j],
                 sum);
  }
  sum = WaveSum(sum);
  if (!lane && row < rows)
    scores[row] = sum;
  __shared__ float waves[kSketchThreads / 32];
  const float best =
      attention::BlockMax(row < rows && isfinite(sum) ? sum : -INFINITY, waves);
  if (!threadIdx.x && best > -INFINITY) {
    const unsigned bits = __float_as_uint(best);
    atomicMax(maximum, bits ^ (bits >> 31 ? ~0U : 0x80000000U));
  }
}
__global__ void Rescore(const void* weights, const float* x, float* scores,
                        const unsigned* maximum, unsigned rows, unsigned k,
                        float margin) {
  const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows)
    return;
  const unsigned lane = threadIdx.x % 32, ordered = *maximum;
  const float best =
      __uint_as_float(ordered ^ (ordered >> 31 ? 0x80000000U : ~0U));
  float score = -INFINITY;
  if (ordered && scores[row] >= best - margin)
    score = QuantWarpBlockDot<core::GgmlType::kQ4_K>(weights, row, x, k, lane);
  if (lane == 0)
    scores[row] = score;
}
}  // namespace
hipError_t EncodeSketch(const void* weights, SketchGroup* codes,
                        std::uint8_t* scales, float* row_scales,
                        std::size_t rows, unsigned k, hipStream_t stream) {
  if (k % kQ4KBlockSize != 0 || k / 32 > kSketchThreads)
    return hipErrorInvalidValue;
  if (!rows)
    return hipSuccess;
  EncodeSketchGroups<<<rows, kSketchThreads, 0, stream>>>(
      weights, codes, scales, row_scales, k / 32);
  return hipGetLastError();
}
hipError_t SketchRows(const SketchGroup* codes, const std::uint8_t* scales,
                      const float* row_scales, const void* weights,
                      const float* x, float* logits, std::uint32_t* maximum,
                      unsigned rows, unsigned k, float margin,
                      hipStream_t stream) {
  if (!codes || !scales || !row_scales || !weights || !x || !logits ||
      !maximum || !rows || !k || k % 256 || !(margin >= 0))
    return hipErrorInvalidValue;
  if (auto status = hipMemsetAsync(maximum, 0, sizeof(*maximum), stream);
      status != hipSuccess)
    return status;
  SketchScores<<<(rows - 1) / (kSketchThreads / 32) + 1, kSketchThreads, 0,
                 stream>>>(codes, scales, row_scales, x, logits, maximum, rows,
                           k);
  if (auto status = hipGetLastError(); status != hipSuccess)
    return status;
  Rescore<<<(rows + 7) / 8, 256, 0, stream>>>(weights, x, logits, maximum, rows,
                                              k, margin);
  if (auto status = hipGetLastError(); status != hipSuccess)
    return status;
  return hipMemsetAsync(maximum, 0, sizeof(*maximum), stream);
}
hipError_t PrepareSketch() {
  hipFuncAttributes attr{};
  return hipFuncGetAttributes(&attr,
                              reinterpret_cast<const void*>(SketchScores));
}
}  // namespace gufo::hip::ggml
