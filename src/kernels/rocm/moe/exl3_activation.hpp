#pragma once

#include "src/core/quant/exl3/device.hpp"
#include "src/core/quant/exl3/trellis.hpp"
#include "src/kernels/rocm/activation/sigmoid.hpp"

namespace gufo::quant::exl3::bucket {
namespace arithmetic = gufo::hip::exl3;

/// Four adjacent FP16 bit patterns, one 8-byte (streaming) store.
using Half4Bits = std::uint16_t __attribute__((ext_vector_type(4)));

template<bool Streaming>
__device__ __forceinline__ void Store(Half4Bits bits, Half4Bits* destination) {
  if constexpr (Streaming)
    __builtin_nontemporal_store(bits, destination);
  else
    __builtin_memcpy(destination, &bits, sizeof(bits));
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

__device__ __forceinline__ auto LoadSigns(const _Float16* signs) {
  struct SignValues {
    _Float16 values[4];
  };
  // The EXL3 upload aligns each sign vector, and each lane reads four halves.
  std::uint64_t bits;
  __builtin_memcpy(&bits, __builtin_assume_aligned(signs, 8), sizeof(bits));
  asm volatile("" : "+v"(bits));
  return __builtin_bit_cast(SignValues, bits);
}

template<class Input>
__device__ __forceinline__ void RotateActivation(
    const Input* gate, const Input* up, const _Float16* gate_signs,
    const _Float16* up_signs, const _Float16* down_signs, unsigned lane,
    unsigned first, float (&result)[4], float* activation) {
  float other[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    result[j] = static_cast<float>(gate[j]);
    other[j] = static_cast<float>(up[j]);
  }
  arithmetic::RestoreOutputValues(result, lane,
                                  LoadSigns(gate_signs + first).values);
  arithmetic::RestoreOutputValues(other, lane,
                                  LoadSigns(up_signs + first).values);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    result[j] = ::gufo::hip::activation::SiluF(result[j]) * other[j];
    if (activation)
      activation[j] = result[j];
  }
  arithmetic::RotateInputValues(result, lane, 0,
                                LoadSigns(down_signs + first).values);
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

// The kernels below address either original assignment order or expert-packed
// order. The inverse map lets token-ordered prefill coalesce the input reads.
struct AssignedRows {
  const int* ids;
  unsigned size;
  __device__ unsigned Count() const { return size; }
  __device__ unsigned Expert(unsigned row) const { return ids[row]; }
  __device__ unsigned Slot(unsigned row) const { return row; }
};
struct PackedRows {
  const unsigned* offsets;
  const int* slots;
  unsigned experts;
  __device__ unsigned Count() const { return offsets[experts]; }
  __device__ unsigned Expert(unsigned row) const {
    return BucketExpert(offsets, experts, row);
  }
  __device__ unsigned Slot(unsigned row) const { return slots[row]; }
};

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

// A wave restores the two projected H128 segments, computes SwiGLU and
// rotates into the down projection. Scaling needs one block for the whole
// row to choose a shared power of two before storing each rounded half.
template<bool Scale, bool Streaming, class Raw, class Rows>
__global__ __launch_bounds__(1024) void ActivateExpertRows(
    const DeviceLinear* gate, const DeviceLinear* up, const DeviceLinear* down,
    Rows rows, const Raw* gate_y, const Raw* up_y, std::uint16_t* output,
    std::int32_t* exponents, unsigned width, float* activation) {
  const unsigned lane = threadIdx.x % 32;
  const unsigned first =
      (Scale ? threadIdx.x / 32 : blockIdx.x) * 128 + lane * 4;
  const auto count = rows.Count();
  for (unsigned row = Scale ? blockIdx.x : blockIdx.y; row < count;
       row = Scale ? count : row + gridDim.y) {
    const auto e = rows.Expert(row);
    const auto offset = std::size_t{row} * width + first;
    float values[4];
    RotateActivation(gate_y + offset, up_y + offset,
                     reinterpret_cast<const _Float16*>(gate[e].svh),
                     reinterpret_cast<const _Float16*>(up[e].svh),
                     reinterpret_cast<const _Float16*>(down[e].suh), lane,
                     first, values,
                     !Scale && activation ? activation + offset : nullptr);
    Half4Bits packed;
    unsigned minimum = 0x7fffU, maximum = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      packed[j] =
          __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(values[j]));
      if constexpr (Scale) {
        const unsigned value = packed[j] & 0x7fffU;
        minimum = min(minimum, value == 0 ? 0x7fffU : value);
        maximum = max(maximum, value);
      }
    }
    if constexpr (Scale) {
      const int exponent = BlockExponent<32>(minimum, maximum);
      if (threadIdx.x == 0)
        exponents[row] = exponent;
      if (exponent > 0)
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
          packed[j] = ScaleHalf(packed[j], exponent);
    }
    Store<Streaming>(packed, reinterpret_cast<Half4Bits*>(output + offset));
  }
}

}  // namespace gufo::quant::exl3::bucket
