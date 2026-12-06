#ifndef GUFO_CORE_QUANT_EXL3_COMBINE_HPP_
#define GUFO_CORE_QUANT_EXL3_COMBINE_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/quant/exl3/device.hpp"
#include "src/core/quant/exl3/trellis.hpp"

namespace gufo::quant::exl3 {

/// What the EXL3 prefill MoE combine reads: the packed FP16 raw down dots
/// (Exl3PrefillExpertsRaw), their expert bank and inverse slot map, the
/// routing weights and the gated shared expert. The routed decode combine
/// reads FP32 raw rows in assignment order instead (no inverse).
struct Exl3PrefillMoeRows {
  const quant::exl3::DeviceLinear* bank{nullptr};
  const std::int32_t* ids{nullptr};  ///< Original [token][slot] routing IDs.
  const std::int32_t* inverse{nullptr};
  const void* raw{nullptr};  ///< _Float16 [packed][width]
  const float* weights{nullptr};
  const float* shared{nullptr};
  const float* gate{nullptr};
  unsigned gate_stride{0};
  unsigned used{0};
  unsigned width{0};
};

#if defined(__HIPCC__)
/// One wave: token t's MoE output for the 128 columns from segment * 128,
/// four per lane. Each slot's raw row is restored (inverse Hadamard and
/// sign/scale vector) and weighted in slot order, then the gated shared
/// expert is added. The same expression serves fused and standalone stores.
/// RawT/kPacked: _Float16 rows at their inverse (packed) positions, or the
/// routed decode's FP32 rows in assignment order (inverse unused).
template<typename RawT, bool kPacked>
__device__ __forceinline__ void Exl3MoeSegment(const Exl3PrefillMoeRows& m,
                                               unsigned t, unsigned segment,
                                               unsigned lane, float (&out)[4]) {
  namespace arithmetic = gufo::hip::exl3;
  const unsigned first = segment * 128 + lane * 4;
  float acc[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    acc[j] = 0.0F;
    asm volatile("" : "+v"(acc[j]));
  }
  for (unsigned slot = 0; slot < m.used; ++slot) {
    const unsigned assignment = t * m.used + slot;
    const unsigned packed =
        kPacked ? static_cast<unsigned>(m.inverse[assignment]) : assignment;
    // Routing IDs and inverse rows share the original token/slot order.
    // Reuse the ID instead of searching bucket offsets for every segment.
    const auto expert = static_cast<unsigned>(m.ids[assignment]);
    const auto* svh = reinterpret_cast<const _Float16*>(m.bank[expert].svh);
    const auto offset = std::size_t{packed} * m.width + first;
    // Read adjacent operands together before the arithmetic pins, which
    // otherwise serialize four independent loads and their waits.
    RawT raw[4];
    _Float16 signs[4];
    __builtin_memcpy(raw, static_cast<const RawT*>(m.raw) + offset,
                     sizeof(raw));
    __builtin_memcpy(signs, svh + first, sizeof(signs));
    float v[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      v[j] = static_cast<float>(raw[j]);
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      asm volatile("" : "+v"(v[j]));
    arithmetic::RestoreOutputValues(v, lane, signs);
    const float w = m.weights[assignment];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      float a = acc[j] + w * v[j];
      asm volatile("" : "+v"(a));
      acc[j] = a;
    }
  }
  const float g = m.gate[std::size_t{t} * m.gate_stride];
  const float sig = 1.0f / (1.0f + __expf(-g));
  float shared[4];
  __builtin_memcpy(shared, m.shared + std::size_t{t} * m.width + first,
                   sizeof(shared));
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    float o = acc[j] + sig * shared[j];
    // Keep the stored sum rounded before the consuming projection.
    asm volatile("" : "+v"(o));
    out[j] = o;
  }
}

__device__ __forceinline__ void Exl3PrefillMoeSegment(
    const Exl3PrefillMoeRows& m, unsigned t, unsigned segment, unsigned lane,
    float (&out)[4]) {
  Exl3MoeSegment<_Float16, true>(m, t, segment, lane, out);
}
#endif

}  // namespace gufo::quant::exl3

#endif  // GUFO_CORE_QUANT_EXL3_COMBINE_HPP_
