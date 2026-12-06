#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/ggml/sketch.hpp"

namespace gufo::hip::ggml {
namespace {
__global__ void SketchScores(const SketchGroup* codes,
                             const std::uint8_t* scales,
                             const float* row_scales, const float* x,
                             float* scores, unsigned* maximum, unsigned rows,
                             unsigned k) {
  const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows)
    return;
  const unsigned lane = threadIdx.x % 32;
  const size_t first = size_t(row) * (k / 32);
  float sum = 0;
  for (unsigned g = 0; g < k / 32; ++g) {
    const unsigned word = codes[first + g].words[lane / 16];
    const unsigned shift = 8 * (lane % 4) + 2 * ((lane % 16) / 4);
    const float value = float((word >> shift) & 3) - 1.5F;
    const float scale = row_scales[row] * exp2f(-float(scales[first + g]) / 16);
    sum = fmaf(value * scale, x[32 * g + lane], sum);
  }
  for (int shift = 16; shift; shift /= 2)
    sum += __shfl_xor(sum, shift, 32);
  if (lane == 0) {
    scores[row] = sum;
    if (isfinite(sum)) {
      const unsigned bits = __float_as_uint(sum);
      atomicMax(maximum, bits ^ (bits >> 31 ? ~0U : 0x80000000U));
    }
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
    score = QuantWarpBlockDot(core::GgmlType::kQ4_K, weights, row, x, k, lane,
                              0, 1);
  if (lane == 0)
    scores[row] = score;
}
}  // namespace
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
  SketchScores<<<(rows + 7) / 8, 256, 0, stream>>>(codes, scales, row_scales, x,
                                                   logits, maximum, rows, k);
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
