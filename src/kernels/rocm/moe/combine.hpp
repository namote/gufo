#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::hip::moe {
// Add the optional shared expert after the selected experts, in F32.
template<unsigned Width>
__device__ __forceinline__ void AddShared(float (&sum)[Width],
                                          const float* shared, float gate) {
  float values[Width];
  __builtin_memcpy(values, shared, sizeof(values));
#pragma unroll
  for (unsigned i = 0; i < Width; ++i)
    sum[i] += gate * values[i];
}

/// How a routed sum adds its slots. kContracted leaves the expression to
/// the compiler (one fused multiply-add per slot where it contracts);
/// kRoundedProducts rounds every weighted output before adding it in slot
/// order, the arithmetic of the fused decode mixer's epilogue
/// (HcMixQ8Fused), so a standalone epilogue can reproduce its rows.
enum class SlotSum { kContracted, kRoundedProducts };

// A reader returns the output columns of one assigned expert, optionally
// restoring a quantized projection before applying its routing weight.
template<unsigned Width, SlotSum Order = SlotSum::kContracted, class Read>
__device__ __forceinline__ void CombineRow(const float* weights, unsigned slots,
                                           Read read, float (&sum)[Width]) {
#pragma unroll
  for (unsigned c = 0; c < Width; ++c)
    sum[c] = 0.f;
  for (unsigned s = 0; s < slots; ++s) {
    float values[Width];
    read(s, values);
    const float weight = weights ? weights[s] : 1.f;
#pragma unroll
    for (unsigned c = 0; c < Width; ++c) {
      if constexpr (Order == SlotSum::kRoundedProducts) {
#pragma clang fp contract(off) reassociate(off)
        const float product = weight * values[c];
        sum[c] = sum[c] + product;
      } else
        sum[c] += weight * values[c];
    }
  }
}
template<unsigned Width, SlotSum Order = SlotSum::kContracted, class T>
__device__ __forceinline__ void CombineRow(const T* expert,
                                           const float* weights, unsigned slots,
                                           unsigned stride,
                                           float (&sum)[Width]) {
  CombineRow<Width, Order>(
      weights, slots,
      [&](unsigned slot, float (&values)[Width]) {
        T v[Width];
        __builtin_memcpy(v, expert + std::size_t(slot) * stride, sizeof(v));
#pragma unroll
        for (unsigned c = 0; c < Width; ++c)
          values[c] = static_cast<float>(v[c]);
      },
      sum);
}
}  // namespace gufo::hip::moe
