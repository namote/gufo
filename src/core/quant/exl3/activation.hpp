#pragma once

#include "src/core/quant/exl3/device.hpp"
#include "src/core/quant/exl3/trellis.hpp"

namespace gufo::quant::exl3::bucket {
namespace arithmetic = gufo::hip::exl3;

/// Four adjacent FP16 bit patterns, one 8-byte (streaming) store.
using Half4Bits = std::uint16_t __attribute__((ext_vector_type(4)));

template<bool Streaming>
__device__ __forceinline__ void Store(Half4Bits bits, Half4Bits* destination) {
  if constexpr (Streaming)
    __builtin_nontemporal_store(bits, destination);
  else
    *destination = bits;
}

// Scale only the already-rounded FP16 values. min/max are absolute FP16
// bit patterns, so this classification is independent of half-denormal mode.
__device__ __forceinline__ int DownExponent(unsigned minimum,
                                            unsigned maximum) {
  if (maximum >= 0x7c00U)
    return -1;
  if (minimum >= 0x400U)  // Includes the all-zero row (minimum == 0x7fff).
    return 0;
  const int shift = __clz(minimum) - 21;  // 1..10, to make minimum normal.
  return (maximum >> 10) + shift <= 30 ? shift : -1;
}

__device__ __forceinline__ std::uint16_t ScaleHalf(std::uint16_t bits,
                                                   int exponent) {
  const unsigned value = bits & 0x7fffU;
  if (value == 0 || exponent <= 0)
    return bits;
  if (value >= 0x400U)
    return bits + (exponent << 10);
  const int normalize = __clz(value) - 21;
  const unsigned significand = value << normalize;
  return (bits & 0x8000U) | ((1 + exponent - normalize) << 10) |
         (significand & 0x3ffU);
}

template<class Input>
__device__ __forceinline__ void RotateActivation(
    const Input* gate, const Input* up, const _Float16* gate_signs,
    const _Float16* up_signs, const _Float16* down_signs, unsigned lane,
    unsigned first, float (&result)[4], float* activation = nullptr) {
  float other[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    result[j] = static_cast<float>(gate[j]);
    other[j] = static_cast<float>(up[j]);
  }
  arithmetic::RestoreOutputValues(result, lane, gate_signs + first);
  arithmetic::RestoreOutputValues(other, lane, up_signs + first);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const float g = result[j];
    result[j] = (g / (1.F + expf(-g))) * other[j];
    if (activation)
      activation[j] = result[j];
  }
  arithmetic::RotateInputValues(result, lane, first, down_signs);
}

template<unsigned MaxWaves>
__device__ __forceinline__ int BlockExponent(unsigned minimum,
                                             unsigned maximum) {
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32,
                 waves = blockDim.x / 32;
  for (unsigned o = 16; o != 0; o >>= 1) {
    minimum = min(minimum, __shfl_xor(minimum, o, 32));
    maximum = max(maximum, __shfl_xor(maximum, o, 32));
  }
  __shared__ unsigned minima[MaxWaves], maxima[MaxWaves];
  if (lane == 0) {
    minima[wave] = minimum;
    maxima[wave] = maximum;
  }
  __syncthreads();
  minimum = 0x7fffU;
  maximum = 0;
  for (unsigned i = 0; i < waves; ++i) {
    minimum = min(minimum, minima[i]);
    maximum = max(maximum, maxima[i]);
  }
  return DownExponent(minimum, maximum);
}

__device__ __forceinline__ int ScaleRotatedValues(const float (&values)[4],
                                                  uint16_t (&bits)[4]) {
  unsigned minimum = 0x7fffU, maximum = 0;
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    float scaled = values[j];
    asm volatile("" : "+v"(scaled));
    bits[j] = __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(scaled));
    const unsigned value = bits[j] & 0x7fffU;
    if (value != 0)
      minimum = min(minimum, value);
    maximum = max(maximum, value);
  }
  return BlockExponent<32>(minimum, maximum);
}
__device__ __forceinline__ unsigned BucketExpert(const unsigned* offsets,
                                                 unsigned experts,
                                                 unsigned row) {
  unsigned lo = 0, hi = experts;
  while (lo + 1 < hi) {
    const unsigned mid = (lo + hi) / 2;
    if (offsets[mid] <= row)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

// RotateGateUpBuckets per token: each 128-wide segment of a token's row is
// read once and rotated for each of its `used` assignments (with that
// expert's suh) into the assignment's packed row, found through the inverse
// slot map. The same arithmetic per element; 1/used of the gathered reads.
template<bool Streaming>
__global__ __launch_bounds__(256) void RotateGateUpTokens(
    const DeviceLinear* gate, const DeviceLinear* up,
    const float* __restrict__ input, std::uint16_t* __restrict__ gate_out,
    std::uint16_t* __restrict__ up_out, const std::int32_t* __restrict__ ids,
    const std::int32_t* __restrict__ inverse, unsigned width, unsigned used) {
  const unsigned row = blockIdx.y, lane = threadIdx.x % 32;
  const unsigned segment = blockIdx.x * 8 + threadIdx.x / 32;
  if (segment * 128 >= width)
    return;
  const unsigned first = segment * 128 + lane * 4;
  float x[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    x[j] = input[std::size_t{row} * width + first + j];
  // Each lane broadcasts one assignment in the current group.
  for (unsigned first_slot = 0; first_slot < used; first_slot += 32) {
    const unsigned active = min(32U, used - first_slot);
    const unsigned mine = row * used + first_slot + min(lane, active - 1);
    const int my_packed = inverse[mine];
    const auto my_expert = static_cast<unsigned>(ids[mine]);
    const auto my_gs = reinterpret_cast<std::uintptr_t>(gate[my_expert].suh);
    const auto my_us = reinterpret_cast<std::uintptr_t>(up[my_expert].suh);
#pragma unroll 2
    for (unsigned s = 0; s < active; ++s) {
      const auto packed = static_cast<unsigned>(__shfl(my_packed, s, 32));
      const auto* gs = reinterpret_cast<const _Float16*>(__shfl(my_gs, s, 32));
      const auto* us = reinterpret_cast<const _Float16*>(__shfl(my_us, s, 32));
      float g[4], u[4];
      __builtin_memcpy(g, x, sizeof(g));
      __builtin_memcpy(u, x, sizeof(u));
      arithmetic::RotateInputValues(g, lane, first, gs);
      arithmetic::RotateInputValues(u, lane, first, us);
      Half4Bits gate_bits, up_bits;
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        gate_bits[j] =
            __builtin_bit_cast(uint16_t, static_cast<_Float16>(g[j]));
        up_bits[j] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(u[j]));
      }
      // Streaming stores: the gate/up GEMMs read these rows next, and the
      // slabs (2 x 210 MB at 4,096 tokens) are far larger than the caches,
      // which would otherwise hold them dirty when those reads arrive.
      const auto at = std::size_t{packed} * width + first;
      Store<Streaming>(gate_bits, reinterpret_cast<Half4Bits*>(gate_out + at));
      Store<Streaming>(up_bits, reinterpret_cast<Half4Bits*>(up_out + at));
    }
  }
}

// RestoreActivateRotateBuckets<_Float16> and ScaleDownRows in one pass: one
// block per packed row (a wave per 128-wide segment) forms the FP16 down
// input in registers, reduces its magnitude range over the row exactly as
// ScaleDownRows does on the stored halves, and stores the scaled halves once.
template<bool Streaming>
__global__ __launch_bounds__(1024) void RestoreActivateScaleBuckets(
    const DeviceLinear* gate, const DeviceLinear* up, const DeviceLinear* down,
    const unsigned* offsets, unsigned experts, const _Float16* gate_y,
    const _Float16* up_y, std::uint16_t* output, std::int32_t* exponents,
    unsigned width) {
  const unsigned row = blockIdx.x, lane = threadIdx.x % 32;
  const unsigned wave = threadIdx.x / 32;
  if (row >= offsets[experts])
    return;
  const unsigned lo = BucketExpert(offsets, experts, row);
  const unsigned first = wave * 128 + lane * 4;
  const auto* gs = reinterpret_cast<const _Float16*>(gate[lo].svh);
  const auto* us = reinterpret_cast<const _Float16*>(up[lo].svh);
  const auto* ds = reinterpret_cast<const _Float16*>(down[lo].suh);
  const auto offset = std::size_t{row} * width + first;
  float gv[4];
  RotateActivation(gate_y + offset, up_y + offset, gs, us, ds, lane, first, gv);
  std::uint16_t bits[4];
  const int exponent = ScaleRotatedValues(gv, bits);
  if (threadIdx.x == 0)
    exponents[row] = exponent;
  Half4Bits scaled_bits;
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    scaled_bits[j] = exponent > 0 ? ScaleHalf(bits[j], exponent) : bits[j];
  // Streaming store for the down GEMM that reads the rows next (see
  // RotateGateUpTokens).
  Store<Streaming>(scaled_bits, reinterpret_cast<Half4Bits*>(output + offset));
}

}  // namespace gufo::quant::exl3::bucket
