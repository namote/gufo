#pragma once
#include "src/core/quant/exl3/input_slabs.hpp"
#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"
namespace gufo::hip::activation {
using attention::BlockSum;
using exl3::Exl3InputSlabs;
static __global__ void PleGateKernel(const float* key_n, const float* query_n,
                                     const float* value, float* gated,
                                     std::uint32_t hidden,
                                     std::uint32_t streams) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float dot = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    dot += key_n[base + i] * query_n[base + i];
  }
  dot = BlockSum(dot, shared);
  const float sc = dot * rsqrtf(static_cast<float>(hidden));
  const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
  const float sign = sc < 0.0f ? -1.0f : (sc > 0.0f ? 1.0f : 0.0f);
  const float gate = SigmoidF(sign * mag);
  const float* v = value + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    gated[base + i] = v[i] * gate;
  }
}

static __global__ void PleInjectKernel(float* res, const float* gated,
                                       const float* conv, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    res[i] += gated[i] + conv[i];
  }
}

static __launch_bounds__(256) __global__
    void SigmoidMulRotateKernel(float* __restrict__ x,
                                const float* __restrict__ g, std::uint32_t rows,
                                std::uint32_t width, Exl3InputSlabs slabs) {
  const std::uint32_t segments = width / hip::exl3::kSegment;
  const std::uint32_t item = blockIdx.x * 8 + threadIdx.x / 32;
  const std::uint32_t lane = threadIdx.x % 32;
  if (item >= rows * segments)
    return;
  const std::uint32_t row = item / segments;
  const std::uint32_t first =
      (item % segments) * hip::exl3::kSegment + 4 * lane;
  float v[4];
#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j) {
    const std::size_t i = std::size_t{row} * width + first + j;
    v[j] = x[i] * SigmoidF(g[i]);
    x[i] = v[j];
  }
  RotateIntoSlabs(v, lane, first, row, slabs);
}

template<bool Gate, bool Q8>
static __global__ void Apply(float* x, const float* gate, float scale,
                             size_t count, size_t width, size_t stride,
                             void* packed) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float y = Gate ? x[i] * SigmoidF(gate[i]) : SiluF(x[i] * scale);
  x[i] = y;
  if constexpr (Q8)
    w8a8::QuantizeQ8_1Lane(y, packed, (i / width) * stride + i % width);
}

static __global__ void Bf16ToF16Kernel(std::uint16_t* data, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count)
    return;
  const std::uint32_t wide = static_cast<std::uint32_t>(data[i]) << 16;
  const float value = __uint_as_float(wide);
  const __half half = __float2half(value);
  data[i] = __half_as_ushort(half);
}

}  // namespace gufo::hip::activation
