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

// One wave scores kSketchRows rows at a time. Lane l takes the K32 group
// pair (2l, 2l + 1) of each 64-group chunk: one 16-byte code load and one
// two-byte scale load per row. The 64 inputs of a pair come from LDS once
// per row batch, so the inner loop is register-only. Byte b of a group's
// code word w holds values 16w + 4j + b in its two-bit slot j, so one mask
// of a shifted word gives four consecutive inputs' codes.
constexpr unsigned kSketchRows = 8;
constexpr unsigned kSketchPasses = 2;
constexpr unsigned kSketchStripe = 68;
constexpr unsigned kSketchBlockRows =
    kSketchThreads / 32 * kSketchRows * kSketchPasses;

__device__ __forceinline__ float SketchWordDot(unsigned word, const float* x,
                                               float dot) {
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned codes = (word >> (2 * j)) & 0x03030303U;
#pragma unroll
    for (unsigned b = 0; b < 4; ++b)
      dot = fmaf(float((codes >> (8 * b)) & 0xffU), x[4 * j + b], dot);
  }
  return dot;
}

__global__ __launch_bounds__(kSketchThreads) void SketchScores(
    const SketchGroup* codes, const std::uint8_t* scales,
    const float* row_scales, const float* x, float* scores, unsigned* maximum,
    unsigned rows, unsigned k) {
  // k inputs in 64-float pair stripes padded to 68 floats, so the 16
  // float4 reads of a pass hit distinct banks across lanes; then 256 scale
  // levels.
  extern __shared__ float4 staged[];
  float* inputs = reinterpret_cast<float*>(staged);
  float* levels = inputs + k / 64 * kSketchStripe;
  for (unsigned i = threadIdx.x; i < k; i += kSketchThreads)
    inputs[i / 64 * kSketchStripe + i % 64] = x[i];
  // The same expansion as the per-group exp2f, tabulated once per block.
  levels[threadIdx.x % 256] = exp2f(-float(threadIdx.x % 256) / 16);
  __syncthreads();
  const unsigned lane = threadIdx.x % 32, groups = k / 32, pairs = groups / 2;
  const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  float maximum_here = -INFINITY;
  for (unsigned pass = 0; pass < kSketchPasses; ++pass) {
    const unsigned row =
        blockIdx.x * kSketchBlockRows +
        (pass * (kSketchThreads / 32) + wave) * kSketchRows;
    if (row >= rows)
      break;
    const unsigned count = min(kSketchRows, rows - row);
    float sums[kSketchRows]{};
    for (unsigned pair = lane; pair < pairs; pair += 32) {
      uint4 words[kSketchRows];
      unsigned exponents[kSketchRows];
#pragma unroll
      for (unsigned r = 0; r < kSketchRows; ++r) {
        if (r >= count)
          continue;
        const auto index = (std::size_t(row) + r) * groups + 2 * pair;
        words[r] = *reinterpret_cast<const uint4*>(codes + index);
        exponents[r] = *reinterpret_cast<const std::uint16_t*>(scales + index);
      }
      float values[64];
#pragma unroll
      for (unsigned i = 0; i < 64; i += 4)
        *reinterpret_cast<float4*>(values + i) =
            *reinterpret_cast<const float4*>(inputs + kSketchStripe * pair +
                                             i);
      float centre[2]{};
#pragma unroll
      for (unsigned h = 0; h < 2; ++h)
#pragma unroll
        for (unsigned i = 0; i < 32; ++i)
          centre[h] += values[32 * h + i];
#pragma unroll
      for (unsigned r = 0; r < kSketchRows; ++r) {
        if (r >= count)
          continue;
        const float row_scale = row_scales[row + r];
        const unsigned w[4] = {words[r].x, words[r].y, words[r].z,
                               words[r].w};
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
          float dot = SketchWordDot(w[2 * h], values + 32 * h, 0.0F);
          dot = SketchWordDot(w[2 * h + 1], values + 32 * h + 16, dot);
          // Codes 0..3 stand for levels -1.5..1.5 times the group scale.
          const float scale =
              row_scale * levels[(exponents[r] >> (8 * h)) & 0xffU];
          sums[r] = fmaf(scale, fmaf(-1.5F, centre[h], dot), sums[r]);
        }
      }
    }
#pragma unroll
    for (unsigned r = 0; r < kSketchRows; ++r) {
      if (r >= count)
        continue;
      const float value = WaveSum(sums[r]);
      if (lane == r)
        scores[row + r] = value;
      if (isfinite(value))
        maximum_here = fmaxf(maximum_here, value);
    }
  }
  __shared__ float waves[kSketchThreads / 32];
  const float best = attention::BlockMax(maximum_here, waves);
  if (!threadIdx.x && best > -INFINITY) {
    const unsigned bits = __float_as_uint(best);
    atomicMax(maximum, bits ^ (bits >> 31 ? ~0U : 0x80000000U));
  }
}

// One wave per 32 rows: each lane tests its row against the margin and the
// wave projects only the survivors, in the one-row Q4_K order.
__global__ __launch_bounds__(256) void Rescore(const void* weights,
                                               const float* x, float* scores,
                                               const unsigned* maximum,
                                               unsigned rows, unsigned k,
                                               float margin) {
  const unsigned lane = threadIdx.x % 32;
  const unsigned first = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 32;
  if (first >= rows)
    return;
  const unsigned row = first + lane, ordered = *maximum;
  const float best =
      __uint_as_float(ordered ^ (ordered >> 31 ? 0x80000000U : ~0U));
  const bool keep = ordered && row < rows && scores[row] >= best - margin;
  auto survivors = static_cast<std::uint32_t>(__ballot(keep));
  float score = -INFINITY;
  while (survivors) {
    const unsigned r = __builtin_ctz(survivors);
    survivors &= survivors - 1;
    const float value =
        QuantWarpBlockDot<core::GgmlType::kQ4_K>(weights, first + r, x, k, lane);
    if (lane == r)
      score = value;
  }
  if (row < rows)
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
      !maximum || !rows || !k || k % 256 || k / 32 > kSketchThreads ||
      !(margin >= 0))
    return hipErrorInvalidValue;
  if (auto status = hipMemsetAsync(maximum, 0, sizeof(*maximum), stream);
      status != hipSuccess)
    return status;
  SketchScores<<<(rows - 1) / kSketchBlockRows + 1, kSketchThreads,
                 (k / 64 * kSketchStripe + 256) * sizeof(float), stream>>>(
      codes, scales, row_scales, x, logits, maximum, rows, k);
  if (auto status = hipGetLastError(); status != hipSuccess)
    return status;
  Rescore<<<(rows + 255) / 256, 256, 0, stream>>>(weights, x, logits, maximum,
                                                  rows, k, margin);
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
