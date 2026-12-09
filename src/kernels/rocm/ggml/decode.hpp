#ifndef GUFO_KERNELS_ROCM_GGML_DECODE_HPP_
#define GUFO_KERNELS_ROCM_GGML_DECODE_HPP_

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <type_traits>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/iq3s_grid.hpp"
#include "src/kernels/rocm/ggml/lane_order.hpp"
#include "src/kernels/rocm/sync.hpp"
#include "src/kernels/rocm/w8a8/block_dot.hpp"

namespace gufo::hip {

// Shared quantized block layouts + quant row-dot helpers for the decode and
// prefill GPU paths, matching the CPU oracles in ggml_dequant.cpp.

constexpr std::size_t kQ5KBlockSize = 256;

struct Q5KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[32];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q5KBlock) == 176, "block_q5_K must be 176 bytes");

constexpr std::size_t kQ6KBlockSize = 256;

struct Q6KBlock {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  __half d;
};
static_assert(sizeof(Q6KBlock) == 210, "block_q6_K must be 210 bytes");

// block_q4_K layout ({half d; half dmin; uint8 scales[12]; uint8 qs[128];},
// 144 bytes, QK_K=256). Eight 32-wide sub-blocks, each with a 6-bit scale and
// a 6-bit minimum: value = d*sc*q - dmin*m.
constexpr std::size_t kQ4KBlockSize = 256;

struct Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

// block_q3_K layout ({uint8 hmask[32]; uint8 qs[64]; uint8 scales[12];
// half d;}, 110 bytes, QK_K=256). Sixteen 16-wide sub-blocks; the scale is a
// 6-bit biased value and the quant is 2 low bits plus an inverted high bit.
constexpr std::size_t kQ3KBlockSize = 256;

struct Q3KBlock {
  std::uint8_t hmask[32];
  std::uint8_t qs[64];
  std::uint8_t scales[12];
  __half d;
};
static_assert(sizeof(Q3KBlock) == 110, "block_q3_K must be 110 bytes");

// block_iq4_nl layout ({half d; uint8 qs[16];}, 18 bytes, QK=32). Non-linear
// 4-bit codebook, one scale per 32 elements.
constexpr std::size_t kIQ4NLBlockSize = 32;

struct IQ4NLBlock {
  __half d;
  std::uint8_t qs[16];
};
static_assert(sizeof(IQ4NLBlock) == 18, "block_iq4_nl must be 18 bytes");

// block_iq4_xs layout ({half d; uint16 scales_h; uint8 scales_l[4];
// uint8 qs[128];}, 136 bytes, QK_K=256). Same codebook as IQ4_NL with eight
// 6-bit sub-block scales split across scales_l (low 4) and scales_h (high 2).
constexpr std::size_t kIQ4XSBlockSize = 256;

struct IQ4XSBlock {
  __half d;
  std::uint16_t scales_h;
  std::uint8_t scales_l[4];
  std::uint8_t qs[128];
};
static_assert(sizeof(IQ4XSBlock) == 136, "block_iq4_xs must be 136 bytes");

// block_iq3_s layout ({half d; uint8 qs[64]; uint8 qh[8]; uint8 signs[32];
// uint8 scales[4];}, 110 bytes, QK_K=256). Each group of four elements is one
// entry of the 512-word grid; signs are carried per group of eight.
constexpr std::size_t kIQ3SBlockSize = 256;

struct IQ3SBlock {
  __half d;
  std::uint8_t qs[64];
  std::uint8_t qh[8];
  std::uint8_t signs[32];
  std::uint8_t scales[4];
};
static_assert(sizeof(IQ3SBlock) == 110, "block_iq3_s must be 110 bytes");

__host__ __device__ constexpr std::size_t QuantBlockBytes(core::GgmlType t) {
  switch (t) {
    case core::GgmlType::kQ5_0:
      return sizeof(quant::block_q5_0);
    case core::GgmlType::kQ5_1:
      return sizeof(quant::block_q5_1);
    case core::GgmlType::kQ8_0:
      return sizeof(Q8_0Block);
    case core::GgmlType::kQ8_K:
      return sizeof(Q8KBlock);
    case core::GgmlType::kQ5_K:
      return sizeof(Q5KBlock);
    case core::GgmlType::kQ6_K:
      return sizeof(Q6KBlock);
    case core::GgmlType::kQ4_K:
      return sizeof(Q4KBlock);
    case core::GgmlType::kQ3_K:
      return sizeof(Q3KBlock);
    case core::GgmlType::kIQ4_NL:
      return sizeof(IQ4NLBlock);
    case core::GgmlType::kIQ4_XS:
      return sizeof(IQ4XSBlock);
    case core::GgmlType::kIQ3_S:
      return sizeof(IQ3SBlock);
    default:
      return 0;
  }
}

__host__ __device__ constexpr std::size_t QuantBlockQK(core::GgmlType t) {
  switch (t) {
    case core::GgmlType::kQ5_0:
    case core::GgmlType::kQ5_1:
      return 32;
    case core::GgmlType::kQ8_0:
      return kQ8_0BlockSize;
    case core::GgmlType::kQ8_K:
      return kQ8KBlockSize;
    case core::GgmlType::kQ5_K:
      return kQ5KBlockSize;
    case core::GgmlType::kQ6_K:
      return kQ6KBlockSize;
    case core::GgmlType::kQ4_K:
      return kQ4KBlockSize;
    case core::GgmlType::kQ3_K:
      return kQ3KBlockSize;
    case core::GgmlType::kIQ4_NL:
      return kIQ4NLBlockSize;
    case core::GgmlType::kIQ4_XS:
      return kIQ4XSBlockSize;
    case core::GgmlType::kIQ3_S:
      return kIQ3SBlockSize;
    default:
      return 0;
  }
}

// unpack the (scale, minimum) pair for Q5_K from the packed
// 12-byte scales array. index 0..7; mirrors CPU GetQ4ScaleMin in
// ggml_dequant.cpp (Q5_K uses the same scale/min encoding as Q4_K).
__device__ inline unsigned KScale(unsigned low, unsigned high, unsigned block) {
  const unsigned lower = low & 63U, upper = (high & 15U) | ((low >> 6U) << 4U);
  return lower ^ ((lower ^ upper) & (0U - (block >> 2U)));
}

template<bool SharedScales = false>
__device__ inline void GetQKScaleMin(std::size_t index,
                                     const std::uint8_t* packed,
                                     std::uint8_t& sc,
                                     std::uint8_t& m) noexcept {
  // Batched projections amortize one extra byte load across token rows and
  // benefit from avoiding divergent execution of the two encodings. Scalar
  // GEMV keeps the fewer-load spelling.
  if constexpr (SharedScales) {
    const std::size_t base = index & 3U;
    const unsigned low = packed[base];
    const unsigned middle = packed[base + 4];
    const unsigned high = packed[base + 8];
    sc = KScale(low, high, index);
    m = KScale(middle, high >> 4, index);
    return;
  }
  if (index < 4) {
    sc = packed[index] & 0x3FU;
    m = packed[index + 4] & 0x3FU;
    return;
  }
  sc = static_cast<std::uint8_t>((packed[index + 4] & 0x0FU) |
                                 ((packed[index - 4] >> 6U) << 4U));
  m = static_cast<std::uint8_t>((packed[index + 4] >> 4U) |
                                ((packed[index] >> 6U) << 4U));
}

__device__ inline constexpr auto kDeviceIq3sGrid = quant::kIq3sGrid;

// unpack the sixteen 6-bit biased Q3_K scales from the packed
// 12-byte array. Mirrors CPU UnpackQ3Scales in ggml_dequant.cpp.
__device__ inline std::int8_t GetQ3KScale(std::size_t index,
                                          const std::uint8_t* packed) noexcept {
  const unsigned low =
      index < 8 ? (packed[index] & 0x0FU) : ((packed[index - 8] >> 4U) & 0x0FU);
  const unsigned high = (packed[8 + (index % 4)] >> (2U * (index / 4))) & 0x03U;
  return static_cast<std::int8_t>(static_cast<int>(low | (high << 4U)) - 32);
}

// unpack one IQ4_XS sub-block scale (index 0..7).
__device__ inline int GetIQ4XSScale(std::size_t index,
                                    const IQ4XSBlock& block) noexcept {
  const int lo = static_cast<int>(
      (block.scales_l[index / 2] >> (4U * (index % 2))) & 0x0FU);
  const int hi = static_cast<int>((block.scales_h >> (2U * index)) & 0x03U);
  return (lo | (hi << 4)) - 32;
}

/// Byte-wise subtraction of a small constant from four packed bytes.
/// Setting bit 7 of every byte first stops a borrow from crossing into the next
/// byte, and the final XOR removes it again, so each byte independently becomes
/// its two's-complement value. Every use here feeds a value that is known to
/// fit in int8 after the subtraction.
__device__ inline std::uint32_t SubBytes(std::uint32_t v,
                                         std::uint32_t bias) noexcept {
  return ((v | 0x80808080U) - bias) ^ 0x80808080U;
}

/// Applies the 16-entry IQ4 codebook to four 4-bit indices at once.
///
/// Two register permutations gather four packed values from the IQ4 codebook.
__device__ inline std::uint32_t Iq4NlLookup4(std::uint32_t nibbles) noexcept {
  constexpr std::uint32_t kTable0 = 0xBFAD9881U;  // entries 0..3
  constexpr std::uint32_t kTable1 = 0xF6EADDCFU;  // entries 4..7
  constexpr std::uint32_t kTable2 = 0x26190D01U;  // entries 8..11
  constexpr std::uint32_t kTable3 = 0x71594535U;  // entries 12..15
  const std::uint32_t low_index = nibbles & 0x07070707U;
  const std::uint32_t lower =
      __builtin_amdgcn_perm(kTable1, kTable0, low_index);
  const std::uint32_t upper =
      __builtin_amdgcn_perm(kTable3, kTable2, low_index);
  const std::uint32_t select = ((nibbles & 0x08080808U) >> 3U) * 0xFFU;
  return (lower & ~select) | (upper & select);
}

// one 16-element sub-block decoded into int8 codes plus an affine
// pair, so that
//
//     w[j] = scale * code[j] - offset      for j in [0, 16)
//
// This is the single primitive the decode GEMV, the prefill WMMA GEMM and the
// embedding lookup all build on. Sixteen is the smallest scale group any of
// these formats uses (Q3_K and Q6_K carry one scale per sixteen elements, the
// rest per thirty-two or per super-block) AND it is exactly the K depth of one
// `wmma_16x16x16_iu8` fragment, so scale is constant within a fragment.
// `offset` is used by the explicit-minimum formats Q4_K, Q5_K and Q5_1.
//
// Expanding a double-width sub-block raised VGPR use from 88 to 120–136.
struct QuantSub16 {
  union {
    std::int8_t q[16];
    std::uint32_t w[4];
  };
  float scale;
  float offset;
};

// Keep the affine arithmetic in F32. Rounding d*scale or dmin*min to
// half can lose the entire result when the two terms nearly cancel.
template<bool Signed = false>
__device__ __forceinline__ auto DecodeHalfAffine(const QuantSub16& weight) {
  using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
  using FloatPair = float __attribute__((ext_vector_type(2)));
  using Halves = _Float16 __attribute__((ext_vector_type(16)));
  HalfPair values[8];
  const auto convert = [&](__half2 pair) {
    const auto q =
        __builtin_convertvector(__builtin_bit_cast(HalfPair, pair), FloatPair);
    if constexpr (Signed)
      return HalfPair{static_cast<_Float16>(__fsub_rn(
                          __fmul_rn(q[0], weight.scale), weight.offset)),
                      static_cast<_Float16>(__fsub_rn(
                          __fmul_rn(q[1], weight.scale), weight.offset))};
    else
      return __builtin_convertvector(q * weight.scale - weight.offset,
                                     HalfPair);
  };
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    values[2 * i] = convert(ByteCodePair<Signed, false>(weight.w[i]));
    values[2 * i + 1] = convert(ByteCodePair<Signed, true>(weight.w[i]));
  }
  return __builtin_bit_cast(Halves, values);
}

template<bool FiveBit>
__device__ inline void DecodeAffineCodes(unsigned block,
                                         const std::uint32_t (&low)[4],
                                         const std::uint32_t* high,
                                         QuantSub16& out) {
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    out.w[i] = (low[i] >> (4 * (block & 1))) & 0x0f0f0f0f;
    if constexpr (FiveBit)
      out.w[i] |= ((high[i] >> block) & 0x01010101) << 4;
  }
}

/// Loads sixteen consecutive weight bytes as four 32-bit words. Use memcpy
/// because the strip need not be word aligned.
__device__ inline void LoadQuantWords16(const std::uint8_t* __restrict__ src,
                                        std::uint32_t out[4]) noexcept {
  __builtin_memcpy(out, src, 16);
}

template<core::GgmlType Type>
struct RawWeights {
  static_assert(Type == core::GgmlType::kQ4_K ||
                Type == core::GgmlType::kQ5_K ||
                Type == core::GgmlType::kQ6_K || Type == core::GgmlType::kQ8_0);
  std::uint32_t low[4],
      high[Type == core::GgmlType::kQ5_K || Type == core::GgmlType::kQ6_K ? 4
                                                                          : 1];
  uint4 header;
  __half d;
  unsigned sub;
  int signed_scale;
};
template<core::GgmlType Type>
__device__ __forceinline__ RawWeights<Type> LoadRaw(
    const void* row, unsigned sub, const uint4* header = nullptr) {
  using core::GgmlType;
  RawWeights<Type> r{};
  r.sub = sub;
  const unsigned sb = (sub / 2) % 8, lane = (sub % 2) * 16;
  if constexpr (Type == GgmlType::kQ8_0) {
    const auto& b = static_cast<const Q8_0Block*>(row)[sub / 2];
    r.d = b.d;
    __builtin_memcpy(r.low, b.qs + lane, 16);
  } else if constexpr (Type == GgmlType::kQ4_K || Type == GgmlType::kQ5_K) {
    using Block =
        std::conditional_t<Type == GgmlType::kQ5_K, Q5KBlock, Q4KBlock>;
    const auto& b = static_cast<const Block*>(row)[sub / 16];
    if (header)
      r.header = *header;
    else {
      __builtin_memcpy(&r.header.x, &b, sizeof(r.header.x));
      r.header.y = b.scales[sb & 3];
      r.header.z = b.scales[(sb & 3) + 4];
      r.header.w = b.scales[(sb & 3) + 8];
    }
    LoadQuantWords16(b.qs + (sb / 2) * 32 + lane, r.low);
    if constexpr (Type == GgmlType::kQ5_K)
      LoadQuantWords16(b.qh + lane, r.high);
  } else if constexpr (Type == GgmlType::kQ6_K) {
    const auto& b = static_cast<const Q6KBlock*>(row)[sub / 16];
    unsigned half = sb / 4, segment = sb % 4;
    r.d = b.d;
    r.signed_scale = b.scales[half * 8 + segment * 2 + (sub % 2)];
    LoadQuantWords16(b.ql + half * 64 + (segment % 2) * 32 + lane, r.low);
    LoadQuantWords16(b.qh + half * 32 + lane, r.high);
  }
  return r;
}
template<core::GgmlType Type, bool Cached = false>
__device__ __forceinline__ QuantSub16 DecodeRaw(const RawWeights<Type>& r) {
#pragma clang fp reassociate(off)
  using core::GgmlType;
  QuantSub16 q;
  q.offset = 0;
  unsigned sb = (r.sub / 2) % 8;
  if constexpr (Type == GgmlType::kQ8_0) {
    __builtin_memcpy(q.w, r.low, 16);
    q.scale = __half2float(r.d);
  } else if constexpr (Type == GgmlType::kQ4_K || Type == GgmlType::kQ5_K) {
    const unsigned shift = Cached ? (sb & 3) * 8 : 0;
    const unsigned high = r.header.w >> shift;
    q.scale = __half2float(__ushort_as_half(r.header.x)) *
              KScale((r.header.y >> shift) & 255, high, sb);
    q.offset = __half2float(__ushort_as_half(r.header.x >> 16)) *
               KScale((r.header.z >> shift) & 255, high >> 4, sb);
    DecodeAffineCodes<Type == GgmlType::kQ5_K>(sb, r.low, r.high, q);
  } else if constexpr (Type == GgmlType::kQ6_K) {
    q.scale = __half2float(r.d) * static_cast<float>(r.signed_scale);
    unsigned seg = sb % 4;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      q.w[i] = SubBytes(((r.low[i] >> (seg >= 2 ? 4 : 0)) & 0x0f0f0f0f) |
                            (((r.high[i] >> (2 * seg)) & 0x03030303) << 4),
                        0x20202020);
  }
  return q;
}

/// Decodes the `sub16`-th 16-element sub-block of the row starting at `row`.
/// `row` must point at the first block of the row for `type`.
template<class Block>
__device__ inline void DecodeFiveBitRow(const Block& block, unsigned half,
                                        QuantSub16& out) {
  const auto high = block.high >> (16 * half);
  const unsigned shift = 4 * half;
  out.scale = __half2float(__ushort_as_half(block.d));
  constexpr bool affine = requires { block.minimum; };
  if constexpr (affine)
    out.offset = -__half2float(__ushort_as_half(block.minimum));
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    std::uint32_t low;
    __builtin_memcpy(&low, block.low + 4 * i, sizeof(low));
    // Spread the four high bits to bit 4 of their respective bytes.
    const auto top = ((((high >> (4 * i)) & 15U) * 0x01020408U) & 0x08080808U)
                     << 1;
    const auto codes = ((low >> shift) & 0x0f0f0f0fU) | top;
    out.w[i] = affine ? codes : SubBytes(codes, 0x10101010U);
  }
}

template<bool SharedScales, class Block>
__device__ inline void DecodeAffineSub16(const void* row, std::size_t sub16,
                                         QuantSub16& out) {
  const auto& block = static_cast<const Block*>(row)[sub16 / 16];
  const unsigned sb32 = (sub16 / 2) % 8, lane = (sub16 % 2) * 16;
  std::uint32_t low[4], high[4];
  LoadQuantWords16(block.qs + (sb32 / 2) * 32 + lane, low);
  if constexpr (std::is_same_v<Block, Q5KBlock>)
    LoadQuantWords16(block.qh + lane, high);
  DecodeAffineCodes<std::is_same_v<Block, Q5KBlock>>(sb32, low, high, out);
  std::uint8_t scale, minimum;
  GetQKScaleMin<SharedScales>(sb32, block.scales, scale, minimum);
  out.scale = __half2float(block.d) * static_cast<float>(scale);
  out.offset = __half2float(block.dmin) * static_cast<float>(minimum);
}

// The first K16 sub-block of a Q4_K/Q5_K strip; the strip's second
// fragment is the sub-block two after it (32 elements apart).
constexpr unsigned AffineStripFirst(unsigned strip) {
  return strip * 2 - strip % 8 % 2;
}

// Both K16 fragments of one Q4_K/Q5_K strip from one load of its bytes.
template<core::GgmlType Type>
__device__ inline void DecodeAffineStrip(const void* row, unsigned strip,
                                         QuantSub16& low, QuantSub16& high) {
  constexpr bool kFiveBit = Type == core::GgmlType::kQ5_K;
  using Block = std::conditional_t<kFiveBit, Q5KBlock, Q4KBlock>;
  const auto& block = static_cast<const Block*>(row)[strip / 8];
  const unsigned sub = strip % 8, first = AffineStripFirst(strip);
  RawWeights<Type> raw;
  __builtin_memcpy(&raw.header, &block, sizeof(raw.header));
  LoadQuantWords16(block.qs + sub * 16, raw.low);
  if constexpr (kFiveBit)
    LoadQuantWords16(block.qh + (sub % 2) * 16, raw.high);
  raw.sub = first;
  low = DecodeRaw<Type, true>(raw);
  raw.sub = first + 2;
  high = DecodeRaw<Type, true>(raw);
}

template<core::GgmlType Type, unsigned Products = 1, class Apply>
__device__ inline void ForAffineStrips(const void* row, unsigned k,
                                       unsigned lane, Apply apply,
                                       const void* paired = nullptr) {
  static_assert(Products == 1 || Products == 2);
  const void* rows[]{row, paired};
  // Two K16 fragments (32 elements apart) share the same packed strip.
  const unsigned strips = k / kQ4KBlockSize * (kQ4KBlockSize / 32);
  for (unsigned strip = lane; strip < strips; strip += 32) {
    QuantSub16 weights[2][Products];
#pragma unroll
    for (unsigned p = 0; p < Products; ++p)
      DecodeAffineStrip<Type>(rows[p], strip, weights[0][p], weights[1][p]);
    apply(AffineStripFirst(strip), weights[0], weights[1]);
  }
}

__device__ inline void DecodeQ6Sub16(const Q6KBlock& block, unsigned sub16,
                                     const std::uint32_t (&low)[4],
                                     const std::uint32_t (&high)[4],
                                     QuantSub16& out) {
  const unsigned segment = sub16 / 2 % 4;
  const unsigned low_shift = segment / 2 * 4, high_shift = segment * 2;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const auto lo = (low[i] >> low_shift) & 0x0F0F0F0FU;
    const auto hi = (high[i] >> high_shift) & 0x03030303U;
    out.w[i] = SubBytes(lo | (hi << 4), 0x20202020U);
  }
  out.scale = __half2float(block.d) * float(block.scales[sub16]);
  out.offset = 0;
}

template<class Apply>
__device__ inline void ForQ6Strips(const void* row, unsigned k, unsigned lane,
                                   Apply apply) {
  const auto* blocks = static_cast<const Q6KBlock*>(row);
  const unsigned strips = k / kQ6KBlockSize * (kQ6KBlockSize / 32);
  for (unsigned strip = lane; strip < strips; strip += 32) {
    const auto& block = blocks[strip / 8];
    const unsigned sub = strip % 8;
    std::uint32_t low[4], high[4];
    LoadQuantWords16(block.ql + sub * 16, low);
    LoadQuantWords16(block.qh + (sub / 4 * 2 + sub % 2) * 16, high);
    // A low strip holds segment s and s+2. The high strip holds both.
    const unsigned first = sub / 4 * 8 + sub % 4;
    QuantSub16 weight;
#pragma unroll 1
    for (unsigned half = 0; half < 2; ++half) {
      const unsigned j = first + half * 4;
      DecodeQ6Sub16(block, j, low, high, weight);
      apply(weight, strip / 8 * 16 + j);
    }
  }
}

// Both K16 sub-blocks of a Q4_K/Q5_K/Q6_K strip (LaneSub16's even step
// `sub16` and the odd step after it) from one load of the shared bytes;
// each equals DecodeQuantSub16 of that sub-block.
template<core::GgmlType Type, bool SharedScales>
__device__ inline void DecodeStripPair(const void* __restrict__ row,
                                       std::size_t sub16, QuantSub16& first,
                                       QuantSub16& second) noexcept {
  if constexpr (Type == core::GgmlType::kQ6_K) {
    const auto& blk = static_cast<const Q6KBlock*>(row)[sub16 / 16];
    const unsigned half = sub16 / 8 % 2, segment = sub16 / 2 % 2,
                   lane0 = (sub16 % 2) * 16;
    std::uint32_t low[4], high[4];
    LoadQuantWords16(blk.ql + half * 64 + segment * 32 + lane0, low);
    LoadQuantWords16(blk.qh + half * 32 + lane0, high);
    DecodeQ6Sub16(blk, sub16 % 16, low, high, first);
    DecodeQ6Sub16(blk, sub16 % 16 + 4, low, high, second);
  } else {
    static_assert(Type == core::GgmlType::kQ4_K ||
                  Type == core::GgmlType::kQ5_K);
    constexpr bool kFiveBit = Type == core::GgmlType::kQ5_K;
    using Block = std::conditional_t<kFiveBit, Q5KBlock, Q4KBlock>;
    const auto& block = static_cast<const Block*>(row)[sub16 / 16];
    const unsigned sb32 = (sub16 / 2) % 8, lane = (sub16 % 2) * 16;
    std::uint32_t low[4], high[4];
    LoadQuantWords16(block.qs + (sb32 / 2) * 32 + lane, low);
    if constexpr (kFiveBit)
      LoadQuantWords16(block.qh + lane, high);
    QuantSub16* out[]{&first, &second};
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
      DecodeAffineCodes<kFiveBit>(sb32 + i, low, high, *out[i]);
      std::uint8_t scale, minimum;
      GetQKScaleMin<SharedScales>(sb32 + i, block.scales, scale, minimum);
      out[i]->scale = __half2float(block.d) * static_cast<float>(scale);
      out[i]->offset = __half2float(block.dmin) * static_cast<float>(minimum);
    }
  }
}

template<bool SharedScales = false, class Format>
__device__ inline void DecodeQuantSub16(Format type,
                                        const void* __restrict__ row,
                                        std::size_t sub16,
                                        QuantSub16& out) noexcept {
  out.offset = 0.0F;
  switch (type) {
    case core::GgmlType::kQ5_0:
      DecodeFiveBitRow(static_cast<const quant::block_q5_0*>(row)[sub16 / 2],
                       sub16 % 2, out);
      return;
    case core::GgmlType::kQ5_1:
      DecodeFiveBitRow(static_cast<const quant::block_q5_1*>(row)[sub16 / 2],
                       sub16 % 2, out);
      return;
    case core::GgmlType::kQ8_K: {
      const auto& block = static_cast<const Q8KBlock*>(row)[sub16 / 16];
      __builtin_memcpy(out.q, block.qs + sub16 % 16 * 16, 16);
      out.scale = block.d;
      return;
    }
    case core::GgmlType::kQ8_0: {
      const auto& blk = static_cast<const Q8_0Block*>(row)[sub16 / 2];
      const std::size_t base = (sub16 % 2) * 16;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        out.q[j] = blk.qs[base + j];
      }
      out.scale = __half2float(blk.d);
      return;
    }
    case core::GgmlType::kQ4_K:
      DecodeAffineSub16<SharedScales, Q4KBlock>(row, sub16, out);
      return;
    case core::GgmlType::kQ5_K:
      DecodeAffineSub16<SharedScales, Q5KBlock>(row, sub16, out);
      return;
    case core::GgmlType::kQ6_K: {
      const auto& blk = static_cast<const Q6KBlock*>(row)[sub16 / 16];
      const unsigned half = sub16 / 8 % 2;
      const unsigned segment = sub16 / 2 % 2;
      const unsigned lane0 = (sub16 % 2) * 16;
      std::uint32_t low[4], high[4];
      LoadQuantWords16(blk.ql + half * 64 + segment * 32 + lane0, low);
      LoadQuantWords16(blk.qh + half * 32 + lane0, high);
      DecodeQ6Sub16(blk, sub16 % 16, low, high, out);
      return;
    }
    case core::GgmlType::kQ3_K: {
      const auto& blk = static_cast<const Q3KBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t half = sb32 / 4;
      const std::size_t scale_pair = sb32 % 4;
      const std::size_t lane0 = (sub16 % 2) * 16;
      const unsigned shift = 2U * static_cast<unsigned>(scale_pair);
      const unsigned high_shift =
          static_cast<unsigned>((half * 4) + scale_pair);
      std::uint32_t low_bits[4];
      std::uint32_t mask_bits[4];
      LoadQuantWords16(blk.qs + (half * 32) + lane0, low_bits);
      LoadQuantWords16(blk.hmask + lane0, mask_bits);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t low = (low_bits[i] >> shift) & 0x03030303U;
        const std::uint32_t bit = (mask_bits[i] >> high_shift) & 0x01010101U;
        // low is 0..3 and (bit << 2) is 0 or 4, so the sum stays inside its
        // byte and the biased subtract lands in [-4, 3].
        out.w[i] = SubBytes(low + (bit << 2U), 0x04040404U);
      }
      const std::size_t scale_index =
          (half * 8) + (scale_pair * 2) + (sub16 % 2);
      out.scale = __half2float(blk.d) *
                  static_cast<float>(GetQ3KScale(scale_index, blk.scales));
      return;
    }
    case core::GgmlType::kIQ4_NL: {
      const auto& blk = static_cast<const IQ4NLBlock*>(row)[sub16 / 2];
      const unsigned shift = 4U * static_cast<unsigned>(sub16 % 2);
      std::uint32_t packed[4];
      LoadQuantWords16(blk.qs, packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out.w[i] = Iq4NlLookup4((packed[i] >> shift) & 0x0F0F0F0FU);
      }
      out.scale = __half2float(blk.d);
      return;
    }
    case core::GgmlType::kIQ4_XS: {
      const auto& blk = static_cast<const IQ4XSBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t base = sb32 * 16;
      const unsigned shift = 4U * static_cast<unsigned>(sub16 % 2);
      std::uint32_t packed[4];
      LoadQuantWords16(blk.qs + base, packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out.w[i] = Iq4NlLookup4((packed[i] >> shift) & 0x0F0F0F0FU);
      }
      out.scale =
          __half2float(blk.d) * static_cast<float>(GetIQ4XSScale(sb32, blk));
      return;
    }
    case core::GgmlType::kIQ3_S: {
      const auto& blk = static_cast<const IQ3SBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t within0 = (sub16 % 2) * 16;
      const std::uint8_t qh_byte = blk.qh[sb32];
      // Irregular by construction: every group of four elements is a separate
      // 512-entry grid lookup, applied per element.
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const std::size_t within = within0 + static_cast<std::size_t>(j);
        const std::size_t l = within / 8;
        const std::size_t jj = within % 8;
        const std::size_t grid_half = jj / 4;
        const int shift = static_cast<int>(8 - (2 * l) - grid_half);
        const std::uint32_t grid_index =
            static_cast<std::uint32_t>(
                blk.qs[(sb32 * 8) + (2 * l) + grid_half]) |
            ((static_cast<std::uint32_t>(qh_byte) << shift) & 256U);
        const auto* grid =
            reinterpret_cast<const std::uint8_t*>(&kDeviceIq3sGrid[grid_index]);
        const int magnitude = static_cast<int>(grid[jj % 4]);
        const bool negate = (blk.signs[(sb32 * 4) + l] & (1U << jj)) != 0U;
        out.q[j] = static_cast<std::int8_t>(negate ? -magnitude : magnitude);
      }
      const std::uint8_t scale_byte = blk.scales[sb32 / 2];
      const int nibble =
          (sb32 % 2 == 0) ? (scale_byte & 0x0FU) : (scale_byte >> 4U);
      out.scale = __half2float(blk.d) * static_cast<float>(1 + (2 * nibble));
      return;
    }
    default:
      break;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out.w[i] = 0;
  }
  out.scale = 0.0F;
}

/// Bytes occupied by one logical row of `k` elements in `type`.
__host__ __device__ constexpr std::size_t QuantRowBytes(
    core::GgmlType type, std::size_t k) noexcept {
  const std::size_t qk = QuantBlockQK(type);
  return (qk == 0) ? 0 : ((k / qk) * QuantBlockBytes(type));
}

/// Single-element dequantization for any DecodeQuantSub16-backed format.
/// `row` points at the first block of the row that contains `index`.
__device__ inline float QuantBlockElement(core::GgmlType type,
                                          const void* __restrict__ row,
                                          std::size_t index) noexcept {
  QuantSub16 sub;
  DecodeQuantSub16(type, row, index / 16, sub);
  return (sub.scale * static_cast<float>(sub.q[index % 16])) - sub.offset;
}

__device__ inline float AffineSub16Weight(const QuantSub16& weight,
                                          unsigned j) {
#pragma clang fp reassociate(off) contract(off)
  return __builtin_fmaf(weight.scale, static_cast<float>(weight.q[j]),
                        -weight.offset);
}

template<bool Affine, class X>
__device__ inline float Sub16Dot(const QuantSub16& weight, const X* x,
                                 float dot = 0.0F) {
#pragma clang fp reassociate(off) contract(off)
#pragma unroll
  for (unsigned j = 0; j < 16; ++j) {
    const float w = Affine ? AffineSub16Weight(weight, j) : weight.q[j];
    dot = __builtin_fmaf(w, static_cast<float>(x[j]), dot);
  }
  return Affine ? dot : weight.scale * dot;
}

// A K16 sub-block's step of a lane sum: dot(q, x) (and for Q4_K/Q5_K sum(x)),
// each left to right from zero, then scale * dot (- min * sum(x)) added to
// `sum`. The batched verification rows share the Add* steps. An explicit
// fma(scale, dot, sum) for the scaled step changed a concurrent-fork
// replay (inference_backend_gpu_test); the rounded product stays.
__device__ inline float AddAffineSub16(float sum, const QuantSub16& weight,
                                       float dot, float xsum) {
#pragma clang fp reassociate(off) contract(off)
  return sum + __builtin_fmaf(weight.scale, dot, -(weight.offset * xsum));
}
__device__ inline float AddScaledSub16(float sum, const QuantSub16& weight,
                                       float dot) {
#pragma clang fp reassociate(off) contract(off)
  return sum + weight.scale * dot;
}

template<class X>
__device__ inline float AffineSub16Step(float sum, const QuantSub16& weight,
                                        const X* x) {
#pragma clang fp reassociate(off) contract(off)
  float dot = 0.0F, xsum = 0.0F;
#pragma unroll
  for (unsigned j = 0; j < 16; ++j) {
    const float v = static_cast<float>(x[j]);
    dot = __builtin_fmaf(static_cast<float>(weight.q[j]), v, dot);
    xsum += v;
  }
  return AddAffineSub16(sum, weight, dot, xsum);
}

template<class X>
__device__ inline float ScaledSub16Step(float sum, const QuantSub16& weight,
                                        const X* x) {
  float dot = 0.0F;
#pragma unroll
  for (unsigned j = 0; j < 16; ++j)
    dot = __builtin_fmaf(static_cast<float>(weight.q[j]),
                         static_cast<float>(x[j]), dot);
  return AddScaledSub16(sum, weight, dot);
}

template<core::GgmlType Type, class Apply>
__device__ inline void ForQuantSub16(const void* row, unsigned k, unsigned lane,
                                     Apply apply) {
  constexpr unsigned block = QuantBlockQK(Type);
  for (unsigned sub = lane; sub < (k / block) * (block / 16); sub += 32) {
    QuantSub16 weight;
    DecodeQuantSub16(Type, row, sub, weight);
    apply(sub, weight);
  }
}

// The lane order QuantWarpBlockDot walks for `Type` (strips for Q4_K, Q5_K
// and Q6_K); batched verification instances take their sub-blocks from it.
constexpr Sub16Order Sub16OrderOf(core::GgmlType type) {
  if (type == core::GgmlType::kQ4_K || type == core::GgmlType::kQ5_K)
    return Sub16Order::kAffineStrips;
  return type == core::GgmlType::kQ6_K ? Sub16Order::kQ6Strips
                                       : Sub16Order::kLinear;
}

// One wave owns the entire row. Keep the format out of the K loop, including
// for mixed-format groups, so its scales and byte extraction are constants.
template<core::GgmlType Type, class X>
__device__ inline float QuantWarpBlockDot(const void* base, std::size_t row_idx,
                                          const X* x, unsigned k,
                                          unsigned lane) {
  // Each lane adds its K16 dots in order (LaneSub16): the batched
  // verification rows reproduce exactly this sequence.
#pragma clang fp reassociate(off)
  using core::GgmlType;
  if constexpr (Type == GgmlType::kQ8_0) {
    return Q8BlockLaneDot(base, row_idx, x, k, lane);
  } else {
    const auto* row =
        static_cast<const char*>(base) + row_idx * QuantRowBytes(Type, k);
    float sum = 0;
    if constexpr (Type == GgmlType::kQ8_K) {
      const auto* blocks = reinterpret_cast<const Q8KBlock*>(row);
      for (unsigned b = 0; b < k / kQ8KBlockSize; ++b)
        sum += Q8KBlockPartial(blocks[b], x + b * kQ8KBlockSize, lane);
    } else if constexpr (Type == GgmlType::kQ4_K || Type == GgmlType::kQ5_K) {
      ForAffineStrips<Type>(
          row, k, lane, [&](unsigned j, const auto& low, const auto& high) {
            sum = AffineSub16Step(sum, low[0], x + j * 16);
            sum = AffineSub16Step(sum, high[0], x + (j + 2) * 16);
          });
    } else if constexpr (Type == GgmlType::kQ6_K) {
      ForQ6Strips(row, k, lane, [&](const QuantSub16& weight, unsigned j) {
        sum = ScaledSub16Step(sum, weight, x + j * 16);
      });
    } else {
      ForQuantSub16<Type>(row, k, lane, [&](unsigned sub, const auto& weight) {
#pragma clang fp reassociate(off) contract(off)
        if constexpr (Type == GgmlType::kQ5_1)
          sum = Sub16Dot<true>(weight, x + sub * 16, sum);
        else
          sum = ScaledSub16Step(sum, weight, x + sub * 16);
      });
    }
    return WaveSum(sum);
  }
}

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_KERNELS_ROCM_GGML_DECODE_HPP_
