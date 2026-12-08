#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include "src/kernels/rocm/sync.hpp"
#define GUFO_TILED_HD __host__ __device__
#else
#define GUFO_TILED_HD
#endif

namespace gufo::hip {

// Tiled Q8_1 activation layout (opt-c163-blocked-w8a8).
//
// Activations are written straight into WMMA B-fragment order so both the LDS
// staging copy and the fragment reads are contiguous:
//
//   tile(tt, kb) = [b0: 16 tokens x 16 bytes]   offset   0
//                  [b1: 16 tokens x 16 bytes]   offset 256
//                  [16 fp32 token scales    ]   offset 512
//
// with tt = token / 16 and kb the 32-element K block. The 576-byte stride keeps
// every fragment and scale vector 16-byte aligned. For a token count that is a
// multiple of 16 this is exactly the same total size as the previous row-major
// block_q8_1 payload (36 bytes per 32 elements), followed by the sum sidecar.
constexpr std::size_t kQ8ActTileTokens = 16;
constexpr std::size_t kQ8ActTileBytes = 576;
constexpr std::size_t kQ8ActScaleOffset = 512;
constexpr std::size_t kQ8ActSumTileBytes = kQ8ActTileTokens * sizeof(float);

/// Byte size of the tiled Q8_1 activation buffer for a [batch, k] tensor.
GUFO_TILED_HD inline std::size_t Q8ActTiledBytes(std::size_t batch,
                                                 std::size_t k) {
  const std::size_t tiles = (batch + kQ8ActTileTokens - 1) / kQ8ActTileTokens;
  return tiles * (k / 32) * kQ8ActTileBytes;
}

/// Byte size of the per-token activation-sum sidecar. Keeping it
/// after the tiled payload leaves the Q8_1 layout and every Q8 kernel
/// unchanged.
GUFO_TILED_HD inline std::size_t Q8ActSumBytes(std::size_t batch,
                                               std::size_t k) {
  const std::size_t tiles = (batch + kQ8ActTileTokens - 1) / kQ8ActTileTokens;
  return tiles * (k / 32) * kQ8ActSumTileBytes;
}

GUFO_TILED_HD inline float* Q8ActSumSidecar(void* base, std::size_t batch,
                                            std::size_t k) {
  return reinterpret_cast<float*>(static_cast<std::uint8_t*>(base) +
                                  Q8ActTiledBytes(batch, k));
}

GUFO_TILED_HD inline const float* Q8ActSumSidecar(const void* base,
                                                  std::size_t batch,
                                                  std::size_t k) {
  return reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(base) +
                                        Q8ActTiledBytes(batch, k));
}

GUFO_TILED_HD inline std::int8_t* Q8ActTile(void* base, std::size_t num_blocks,
                                            std::size_t tt, std::size_t kb) {
  return static_cast<std::int8_t*>(base) +
         (((tt * num_blocks) + kb) * kQ8ActTileBytes);
}

GUFO_TILED_HD inline const std::int8_t* Q8ActTile(const void* base,
                                                  std::size_t num_blocks,
                                                  std::size_t tt,
                                                  std::size_t kb) {
  return static_cast<const std::int8_t*>(base) +
         (((tt * num_blocks) + kb) * kQ8ActTileBytes);
}

struct Q8Sample {
  float scale;
  std::int8_t code;
};

template<bool NearestEven = false>
GUFO_TILED_HD inline Q8Sample QuantizeQ8Value(float value, float block_absmax) {
  const float d = block_absmax / 127.0F;
  const float inverse = d != 0.0F ? 1.0F / d : 0.0F;
  const float code = std::isfinite(inverse) ? value * inverse
                                            : (value / block_absmax) * 127.0F;
  if constexpr (NearestEven)
    return {d, static_cast<std::int8_t>(nearbyintf(code))};
  return {d, static_cast<std::int8_t>(roundf(code))};
}

GUFO_TILED_HD inline void StoreQ8PayloadLane(void* y, std::size_t num_blocks,
                                             std::size_t tok, std::size_t blk,
                                             std::size_t lane_id,
                                             Q8Sample sample) {
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::size_t half = lane_id >> 4u;
  const std::size_t pos = lane_id & 15u;
  tile[(half * 256) + (tl * 16) + pos] = sample.code;
  if (lane_id == 0) {
    auto* dst = tile + kQ8ActScaleOffset + tl * sizeof(float);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(dst, &sample.scale, sizeof(float));
#else
    std::memcpy(dst, &sample.scale, sizeof(float));
#endif
  }
}

#if defined(__HIPCC__)
template<bool Reciprocal = false>
struct StrictQ8 {
  float peak, scale, inv = 0;
  __device__ explicit StrictQ8(float p) : peak(p), scale(__fdiv_rn(p, 127.F)) {
    if constexpr (Reciprocal) {
      inv = peak ? __fdiv_rn(127.F, peak) : 0.F;
      if (isfinite(inv) && inv != 0.F)
        scale = __fdiv_rn(1.F, inv);
    } else if (scale) {
      inv = __fdiv_rn(1.F, scale);
    }
  }
  __device__ std::int8_t Code(float x) const {
    const float v =
        isfinite(inv) ? __fmul_rn(x, inv) : __fdiv_rn(x, peak) * 127.F;
    return std::int8_t(fminf(127.F, fmaxf(-127.F, roundf(v))));
  }
};

template<bool Strict = false>
__device__ __forceinline__ Q8Sample QuantizeQ8WaveLane(float value) {
  float maximum = fabsf(value);
  for (int offset = 16; offset > 0; offset >>= 1)
    maximum = fmaxf(maximum, XorLane(maximum, offset));
  if constexpr (Strict) {
    const StrictQ8 quant(maximum);
    return {quant.scale, quant.Code(value)};
  }
  return QuantizeQ8Value(value, maximum);
}

// Eight adjacent lanes own a full K32 block; each lane stores four codes.
__device__ inline void StoreQ8Four(float4 v, void* dst, size_t row, unsigned i,
                                   size_t blocks) {
  float peak =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int off = 4; off; off >>= 1)
    peak = fmaxf(peak, XorLane(peak, off));
  const auto first = QuantizeQ8Value(v.x, peak);
  const auto bits = [](int8_t q) { return unsigned(static_cast<uint8_t>(q)); };
  const auto codes = bits(first.code) |
                     (bits(QuantizeQ8Value(v.y, peak).code) << 8) |
                     (bits(QuantizeQ8Value(v.z, peak).code) << 16) |
                     (bits(QuantizeQ8Value(v.w, peak).code) << 24);
  auto* tile = Q8ActTile(dst, blocks, row / kQ8ActTileTokens, i / 32);
  const auto slot = row % kQ8ActTileTokens;
  __builtin_memcpy(tile + (i % 32 / 16) * 256 + slot * 16 + i % 16, &codes,
                   sizeof(codes));
  if (i % 32 == 0)
    __builtin_memcpy(tile + kQ8ActScaleOffset + slot * sizeof(float),
                     &first.scale, sizeof(float));
}

/// Writes one lane's quantized byte and (lane 0) the block scale into the tiled
/// layout. `lane_id` is the element index inside the 32-element block.
template<bool StoreActivationSum>
__device__ __forceinline__ void StoreQ8ActLane(void* y, std::size_t batch,
                                               std::size_t num_blocks,
                                               std::size_t tok, std::size_t blk,
                                               std::size_t lane_id, float d,
                                               std::int8_t q) {
  StoreQ8PayloadLane(y, num_blocks, tok, blk, lane_id, {d, q});
  if constexpr (StoreActivationSum) {
    int qsum = static_cast<int>(q);
    for (int off = 16; off > 0; off >>= 1) {
      qsum += __shfl_xor(qsum, off);
    }
    if (lane_id == 0) {
      const auto tt = tok / kQ8ActTileTokens;
      const auto tl = tok % kQ8ActTileTokens;
      float* sums = Q8ActSumSidecar(y, batch, num_blocks * 32);
      sums[(((tt * num_blocks) + blk) * kQ8ActTileTokens) + tl] =
          d * static_cast<float>(qsum);
    }
  }
}

/// Zeroes the tail of the last token tile so a batch that is not a multiple of
/// 16 cannot feed uninitialized scales into the GEMM epilogue.
template<bool StoreActivationSum>
__global__ void ZeroQ8ActTailKernel(void* __restrict__ y, std::size_t batch,
                                    std::size_t num_blocks) {
  const std::size_t tail = batch % kQ8ActTileTokens;
  if (tail == 0) {
    return;
  }
  const std::size_t tt = batch / kQ8ActTileTokens;
  const std::size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
  const std::size_t lanes = kQ8ActTileTokens - tail;
  if (idx >= num_blocks * lanes) {
    return;
  }
  const std::size_t kb = idx / lanes;
  const std::size_t tl = tail + (idx % lanes);
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, kb);
  reinterpret_cast<int4*>(tile + (tl * 16))[0] = {};
  reinterpret_cast<int4*>(tile + 256 + (tl * 16))[0] = {};
  *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
      0.0F;
  if constexpr (StoreActivationSum) {
    float* sums = Q8ActSumSidecar(y, batch, num_blocks * 32);
    sums[(((tt * num_blocks) + kb) * kQ8ActTileTokens) + tl] = 0.0F;
  }
}

template<bool StoreActivationSum>
void LaunchZeroQ8ActTail(void* q8_1_out, std::size_t batch, std::size_t k,
                         hipStream_t stream) {
  const std::size_t tail = batch % kQ8ActTileTokens;
  if (tail == 0) {
    return;
  }
  const std::size_t num_blocks = k / 32;
  const std::size_t work = num_blocks * (kQ8ActTileTokens - tail);
  ZeroQ8ActTailKernel<StoreActivationSum>
      <<<static_cast<unsigned int>((work + 255) / 256), 256, 0, stream>>>(
          q8_1_out, batch, num_blocks);
}

#endif

}  // namespace gufo::hip
#undef GUFO_TILED_HD
