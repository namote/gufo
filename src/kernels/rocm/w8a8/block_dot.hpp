#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::hip {
constexpr std::size_t kQ8_0BlockSize = 32;

struct Q8_0Block {
  __half d;
  std::int8_t qs[kQ8_0BlockSize];
};
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

// Eight values stage one dense-panel strip. Sixteen fill a routed WMMA operand.
template<int Width>
struct Q8HalfStrip {
  using Codes = std::int8_t __attribute__((ext_vector_type(Width)));
  using Halves = _Float16 __attribute__((ext_vector_type(Width)));
  std::uint32_t codes[Width / 4];
  // A whole VGPR per scale avoids merging half-registers after the load.
  std::uint32_t scale_bits;

  __device__ static Q8HalfStrip Fetch(const Q8_0Block& block, unsigned offset) {
    Q8HalfStrip raw;
    __builtin_memcpy(&raw.codes, block.qs + offset, sizeof(codes));
    raw.scale_bits = __builtin_bit_cast(std::uint16_t, block.d);
    return raw;
  }
  __device__ Halves Decode() const {
    return __builtin_convertvector(__builtin_bit_cast(Codes, codes), Halves) *
           static_cast<_Float16>(__half2float(__ushort_as_half(scale_bits)));
  }
};

constexpr std::size_t kQ8KBlockSize = 256;

struct Q8KBlock {
  float d;
  std::int8_t qs[kQ8KBlockSize];
  std::int16_t bsums[16];
};
static_assert(sizeof(Q8KBlock) == 292, "block_q8_K must be 292 bytes");

// A K256 block contributes eight codes to each lane of a 32-lane wave.
template<class Input>
__device__ inline float Q8KBlockPartial(const Q8KBlock& weight, const Input* x,
                                        unsigned lane) {
  float dot = 0;
#pragma unroll
  for (unsigned j = 0; j < kQ8KBlockSize / 32; ++j) {
    const unsigned i = lane + 32 * j;
    dot += static_cast<float>(weight.qs[i]) * static_cast<float>(x[i]);
  }
  return weight.d * dot;
}

// Each lane accumulates whole K32 blocks; the wave then combines its partials.
template<class Input>
__device__ inline float Q8BlockLaneDot(const void* weights, std::size_t row,
                                       const Input* x, std::size_t k,
                                       unsigned lane, std::size_t warp = 0,
                                       std::size_t warps = 1) {
  const auto blocks = k / kQ8_0BlockSize;
  const auto* w = static_cast<const Q8_0Block*>(weights) + row * blocks;
  float sum = 0;
  for (std::size_t b = warp * 32 + lane; b < blocks; b += warps * 32) {
    float dot = 0;
#pragma unroll
    for (unsigned i = 0; i < kQ8_0BlockSize; ++i)
      dot += static_cast<float>(w[b].qs[i]) *
             static_cast<float>(x[b * kQ8_0BlockSize + i]);
    sum += __half2float(w[b].d) * dot;
  }
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_xor(sum, off, 32);
  return sum;
}
}  // namespace gufo::hip
