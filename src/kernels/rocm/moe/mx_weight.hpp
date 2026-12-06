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
}  // namespace gufo::hip::moe
