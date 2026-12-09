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

template<bool Signed, bool Upper>
__device__ __forceinline__ __half2 ByteCodePair(unsigned codes) {
  constexpr unsigned selectors = Upper ? 0x03070206U : 0x01050004U;
  constexpr unsigned bias = Signed ? 0xe480e480U : 0xe400e400U;
  const unsigned u = Signed ? codes ^ 0x80808080U : codes;
  // Insert bytes into the mantissa at 1024, where the F16 ULP is one.
  const auto bits = __builtin_amdgcn_perm(u, 0x64646464U, selectors);
  return __hadd2(__builtin_bit_cast(__half2, bits),
                 __builtin_bit_cast(__half2, bias));
}

// A dense panel strip, a routed WMMA operand, or a lane-owned block.
template<int Width>
struct Q8HalfStrip {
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
    const auto scale = __half2half2(__ushort_as_half(scale_bits));
    __half2 result[Width / 2];
#pragma unroll
    for (unsigned i = 0; i < Width / 4; ++i) {
      result[2 * i] = __hmul2(ByteCodePair<true, false>(codes[i]), scale);
      result[2 * i + 1] = __hmul2(ByteCodePair<true, true>(codes[i]), scale);
    }
    return __builtin_bit_cast(Halves, result);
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

// One lane's K32 block step: the in-order dot from zero, then d * dot added
// to `sum`. Explicit FMAs: every Q8_0 dot instance (one-row, batched and the
// routed row stripe) rounds the same way under device fast math.
template<class Input>
__device__ __forceinline__ float Q8BlockStep(const Q8_0Block& block,
                                             const Input* x, float sum) {
  float dot = 0;
#pragma unroll
  for (unsigned i = 0; i < kQ8_0BlockSize; ++i)
    dot = __builtin_fmaf(static_cast<float>(block.qs[i]),
                         static_cast<float>(x[i]), dot);
  return __builtin_fmaf(__half2float(block.d), dot, sum);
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
  for (std::size_t b = warp * 32 + lane; b < blocks; b += warps * 32)
    sum = Q8BlockStep(w[b], x + b * kQ8_0BlockSize, sum);
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_xor(sum, off, 32);
  return sum;
}
}  // namespace gufo::hip
