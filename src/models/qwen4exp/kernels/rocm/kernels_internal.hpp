#ifndef GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_KERNELS_INTERNAL_HPP_
#define GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_KERNELS_INTERNAL_HPP_

// Private to the kernels/rocm/*.hip.cpp translation units: the device helpers,
// layouts and launch constants more than one of them uses. They stay in the
// anonymous namespace, as when the kernels shared one file, so kernel names and
// code are unchanged.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "src/core/hip/detail/kvarn_device.hpp"
#include "src/core/hip/kvarn_layout.hpp"
#include "src/core/quant/exl3/trellis.hpp"
#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/attention/kv_read.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"
#include "src/models/qwen4exp/kernels/rocm/exl3_moe.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/mtp_sampling.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {

using hip::attention::kThreads;

using hip::attention::KvarnFp16RowOf;
using hip::attention::KvRow;

using hip::attention::KvWriteRow;

using hip::attention::SigmoidF;

__device__ __forceinline__ float SoftplusF(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}
__device__ __forceinline__ float SiluF(float x) {
  return x * SigmoidF(x);
}
using ::gufo::hip::XorLane;
using ::gufo::hip::w8a8::Materialize;
using ::gufo::hip::w8a8::Q8_1Block;
using ::gufo::hip::w8a8::QuantizeQ8_1Lane;

__device__ __forceinline__ float Bf16ToF32(std::uint16_t h) {
  return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

/// Reads element i of a Q8_0 / F32 / BF16 / F16 row.
__device__ __forceinline__ float RowElement(const void* row, WeightType type,
                                            std::uint32_t i) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<const float*>(row)[i];
    case WeightType::kBF16:
      return Bf16ToF32(static_cast<const std::uint16_t*>(row)[i]);
    case WeightType::kF16:
      return __half2float(static_cast<const __half*>(row)[i]);
    case WeightType::kQ8_0: {
      const auto* blk = static_cast<const std::uint8_t*>(row) + (i / 32) * 34;
      const __half d = *reinterpret_cast<const __half*>(blk);
      const auto q = static_cast<const std::int8_t*>(
          static_cast<const void*>(blk + 2))[i % 32];
      return __half2float(d) * static_cast<float>(q);
    }
  }
  return 0.0f;
}

__device__ __forceinline__ std::size_t RowBytes(WeightType type,
                                                std::uint32_t k) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<std::size_t>(k) * 4;
    case WeightType::kBF16:
    case WeightType::kF16:
      return static_cast<std::size_t>(k) * 2;
    case WeightType::kQ8_0:
      return static_cast<std::size_t>(k / 32) * 34;
  }
  return 0;
}

using hip::attention::WaveSum;

using hip::attention::BlockMax;
using hip::attention::BlockSum;

/// Four adjacent hidden lanes per thread. This keeps the stream arithmetic in
/// registers while cutting the number of blocks and inject partials by almost
/// four for the model's 2,560-wide, four-stream rows.
__device__ __forceinline__ float4 Load4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 Load4(const __half* p) {
  const auto packed = *reinterpret_cast<const __half2*>(p);
  const auto packed_hi = *reinterpret_cast<const __half2*>(p + 2);
  const float2 lo = __half22float2(packed);
  const float2 hi = __half22float2(packed_hi);
  return float4{lo.x, lo.y, hi.x, hi.y};
}

using ::gufo::hip::kQ8ActScaleOffset;
using ::gufo::hip::kQ8ActTileBytes;
using ::gufo::hip::kQ8ActTileTokens;
using ::gufo::hip::Q8ActTile;

using hip::attention::YarnFrequency;
using hip::attention::YarnScale;

using hip::attention::BlockTableEntry;
using hip::attention::kKvarnFromRecord;
using hip::attention::kKvarnFromStaging;
using hip::attention::kKvarnOrder;
using hip::attention::kKvarnRecord;
using hip::attention::kKvarnSourceRow;
using hip::attention::kKvarnSourceShift;
using hip::attention::KvarnRecordOffset;
using hip::attention::KvarnSource;
using hip::attention::UniformKvRow;

using hip::attention::DispatchKvarnBits;

using hip::attention::KvarnLoad8;

// F16 WMMA fragments (wave32): sixteen halves per lane, eight F32
// accumulators per lane.
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// BF16 fragments carry the same sixteen 16-bit lanes.
using v16bf = __attribute__((ext_vector_type(16))) __bf16;

__device__ __forceinline__ v8f WmmaBf16(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(v16bf, a), __builtin_bit_cast(v16bf, b), c);
}

using hip::attention::Blocks;
using hip::attention::SyncLds;

using ::gufo::hip::Q8_0Block;

// Routed F16 WMMA expert GEMM. The int8 kernel above pays a float epilogue
// and an activation-sum correction every K block because the per-32 scales
// of both operands sit outside the integer dot product; here the weights are
// dequantized to F16 right after the LDS read (each wave decodes only its own
// sixteen rows) and the activations are F16 rows, so the matrix core
// accumulates the whole K extent in F32 with no per-block work. The codes
// stay packed in LDS (4 bits for Q4_K, 4 + 1 for Q5_1), which keeps a
// two-K-block stage at 11-12 KB and five blocks resident per WGP.
//
// A code becomes a half through a byte permute into the mantissa of 1024.0
// (0x6400 | q = 1024 + q exactly for q < 32, the half's unit being 1 there),
// a packed subtract of 1024 (exact), then one packed FMA:
//
//     w = q * scale + bias
//
// with (scale, bias) = (d * sc, -dmin * mn) for Q4_K and (d, m) for Q5_1,
// staged per (row, K block) as a half2.
//
// grid (m / BM, tiles): `tiles[y]` packs the expert in the low 16 bits and
// the token macro tile index in the high 16, so no block is launched for an
// empty tile; the row blocks of one tile are consecutive in dispatch order so
// they share the tile's gathered activations through L2. Block (x, y)
// computes rows x*BM.. of the expert against its
// compact rows [pad_bounds[e] + j*BN, +BN) and scatters them to
// out[rows_out[c]][row] (F32, or F16 with the SwiGLU applied when `out_half`
// is given: the up projection then writes the down projection's input).
constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes

/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes,
                                              __half2 magic, __half2 scale2,
                                              __half2 bias2, __half2& lo,
                                              __half2& hi) {
  const std::uint32_t p0 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const std::uint32_t p1 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
  hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

/// Tile order of the wide prefill GEMMs (grid.x token tiles, grid.y row
/// tiles; upstream #933): token tiles go in groups of kRasterTokens rows,
/// and each group sweeps every row tile in launch order before the next
/// group starts. A group's activations stay in the caches while the weights
/// stream past, as in a 4,096-row pass; one sweep over a 14K-row pass would
/// re-read them from memory for every row tile. Grids of at most 4,096
/// rows keep their order; a narrow pass of 4,097-4,224 rows gets a second
/// group one token tile wide. Only the block-to-tile assignment changes, so
/// every output tile is computed by the same code from the same operands.
constexpr unsigned kRasterTokens = 4096;
struct RasterTile {
  unsigned token_tile;  // absolute token tile
  unsigned group_tile;  // token tile within its group
  unsigned row_tile;
  unsigned group_width;  // token tiles in this group
};
template<int BN>
__device__ __forceinline__ RasterTile GroupedRasterTile() {
  static_assert(kRasterTokens % BN == 0);
  constexpr unsigned kGroupTiles = kRasterTokens / BN;
  const unsigned per_group = kGroupTiles * gridDim.y;
  const unsigned linear = (blockIdx.y * gridDim.x) + blockIdx.x;
  const unsigned group = linear / per_group;
  const unsigned first = group * kGroupTiles;
  const unsigned width = min(kGroupTiles, gridDim.x - first);
  const unsigned rem = linear - (group * per_group);
  return {first + (rem % width), rem % width, rem / width, width};
}

using hip::attention::DenseWeight;
using hip::attention::ProjectRow;

// The separate four-tap convolution's F32 rounding order (SsmConv4Kernel),
// for kernels that convolve their inputs themselves (the projection's LDS
// tile, the fused decode GDN).
__device__ __forceinline__ float SsmConv4Value(float4 w, float x0, float x1,
                                               float x2, float x3) {
  float acc = __fmaf_rn(w.x, x0, __fmul_rn(w.y, x1));
  acc = __fmaf_rn(w.z, x2, acc);
  acc = __fmaf_rn(w.w, x3, acc);
  return SiluF(acc);
}

using hip::attention::FusedClear;
using hip::attention::FusedDone;
using hip::attention::FusedWait;

}  // namespace

/// HcMixF16Gemm's inject logits only: HcMixEpilogueF16Kernel without the mix
/// outputs (hc.hip.cpp), for the GEMM in dense_gemm.hip.cpp.
void HcMixInjectF16(const __half* xn, const float* inject_w, float* inject,
                    std::uint32_t n_tokens, std::uint32_t hidden,
                    hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_KERNELS_INTERNAL_HPP_
