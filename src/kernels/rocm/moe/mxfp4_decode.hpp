#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

// Device decoders of MXFP4 resident rows (core/quant/mxfp4.hpp), shared by
// the routed tile GEMV and the F16 WMMA tiles.
namespace gufo::hip::moe {

// Eight e2m1 codes (element i in bits 4i) to eight F16 values, element 2j
// in the low half of word j. The magnitude's F16 high byte is a byte lookup
// (v_perm over the 8-entry table {0, 0.5, 1, 1.5, 2, 3, 4, 6}); bit 3 of a
// code is the sign; the low byte of every value is zero.
__device__ inline void E2m1Halves(std::uint32_t codes, std::uint32_t* out) {
  constexpr std::uint32_t kLow = 0x3e3c3800u, kHigh = 0x46444240u;
  const auto high_bytes = [](std::uint32_t nibbles) {
    return __builtin_amdgcn_perm(kHigh, kLow, nibbles & 0x07070707u) |
           ((nibbles & 0x08080808u) << 4);
  };
  const auto even = high_bytes(codes & 0x0f0f0f0fu);
  const auto odd = high_bytes((codes >> 4) & 0x0f0f0f0fu);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    out[j] = __builtin_amdgcn_perm(
        odd, even, 0x0cu | j << 8 | 0x0cu << 16 | (4 + j) << 24);
}

/// F16 bits of 2^(s - 127): normal or subnormal, zero below 2^-24 and
/// infinity above 2^15, NaN for 255. Resident scales are row-relative
/// (<= 2^0, flushed blocks 0; core/quant/mxfp4.hpp), so tiles never
/// overflow.
__device__ inline std::uint32_t E8m0Half(std::uint32_t s) {
  const int e = int(s) - 127;
  return s == 255   ? 0x7e00u
         : e > 15   ? 0x7c00u
         : e >= -14 ? std::uint32_t(e + 15) << 10
         : e >= -24 ? 1u << (e + 24)
                    : 0u;
}

/// 2^(s - 127) in F32 (2^-127 is subnormal), NaN for 255.
__device__ inline float E8m0Float(std::uint32_t s) {
  return s == 255 ? __builtin_nanf("")
                  : __uint_as_float(s ? s << 23 : 0x00400000u);
}

}  // namespace gufo::hip::moe
