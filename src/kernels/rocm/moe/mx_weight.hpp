#pragma once
#include <hip/hip_runtime.h>

#include "src/core/quant/mxfp8.hpp"
namespace gufo::hip::moe {
struct MxWeight {
  static constexpr unsigned width = 8;
  const uint8_t* exponent;
  __device__ unsigned Bits(const void* w, size_t offset) const {
    return quant::Mx8Bf16(static_cast<const uint8_t*>(w)[offset],
                          exponent[offset / 32]);
  }
  __device__ void Read(const void* w, size_t row, unsigned i, unsigned k,
                       float* values) const {
    for (unsigned j = 0; j < width; ++j)
      values[j] = __uint_as_float(Bits(w, row * k + i * width + j) << 16);
  }
};
// The E4M3 codes 0x7f and 0xff are NaNs. Exponents outside the
// conversion range cannot produce the required finite BF16 weights.
static __global__ void CheckMxBytes(const uint32_t* words, size_t word_count,
                                    const uint8_t* exponent, size_t groups,
                                    unsigned* bad) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x,
               step = size_t(gridDim.x) * blockDim.x;
  unsigned flags = 0;
  for (size_t j = i; j < word_count; j += step) {
    const uint32_t value = words[j];
    for (unsigned b = 0; b < 4; ++b)
      if (((value >> (8 * b)) & 127) == 127)
        flags |= 1;
  }
  for (size_t j = i; j < groups; j += step)
    if (exponent[j] < quant::kMx8MinExponent ||
        exponent[j] > quant::kMx8MaxExponent)
      flags |= 2;
  if (flags)
    atomicOr(bad, flags);
}
}  // namespace gufo::hip::moe
