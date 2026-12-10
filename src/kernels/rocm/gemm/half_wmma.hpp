#pragma once

#include <stdexcept>

#include "src/core/hip/detail/hadamard.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/exl3/wmma_operand.hpp"
#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/gemm/half_fragments.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/kernels/rocm/gemm/prefill_tile.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
namespace gufo::hip {
namespace {
__device__ __forceinline__ __half
RoundActivation(float value) {  // Keep the FP32 rounding boundary before the
                                // FP16 conversion. Without this
  // register dependency, combining the producer with conversion changes rare
  // halfway values relative to the standalone FP32 producer. No instruction
  // or scratch memory is emitted by this compiler barrier.
  asm volatile("" : "+v"(value));
  return __float2half_rn(value);
}
using gemm::Fragment;
using gemm::HalfFragment;

// Permute 16-byte halves and the LDS row to avoid repeated bank conflicts.
__device__ __forceinline__ HalfFragment LoadSwizzled(const short* p) {
  union {
    HalfFragment f;
    uint4 q[2];
  } bits;
  const unsigned row = threadIdx.x & 15, shift = (row ^ (row >> 2)) & 1;
  bits.q[0] = reinterpret_cast<const uint4*>(p)[shift];
  bits.q[1] = reinterpret_cast<const uint4*>(p)[shift ^ 1];
  return bits.f;
}
__device__ __forceinline__ void StoreSwizzled(short* p, uint4 lo, uint4 hi,
                                              unsigned row) {
  const unsigned shift = (row ^ (row >> 2)) & 1;
  reinterpret_cast<uint4*>(p)[shift] = lo;
  reinterpret_cast<uint4*>(p)[shift ^ 1] = hi;
}

struct HalfWeights {
  uint4 low, high;
};

template<bool Whole>
__device__ __forceinline__ HalfWeights ReadHalfK16(const short* row,
                                                   unsigned k0, unsigned k) {
  short values[16];
  gemm::ReadDotStrip<short, 16, Whole>(row, k0, k, values);
  return __builtin_bit_cast(HalfWeights, values);
}

struct RawIqWeights {
  unsigned data[4], shift;
  float scale;
};

template<gufo::core::GgmlType Type>
__device__ __forceinline__ RawIqWeights
LoadIqRaw(const void* row, unsigned sub, const uint2* header = nullptr) {
  static_assert(Type == gufo::core::GgmlType::kIQ4_XS ||
                Type == gufo::core::GgmlType::kIQ4_NL);
  RawIqWeights weights;
  weights.shift = (sub & 1) * 4;
  if constexpr (Type == gufo::core::GgmlType::kIQ4_XS) {
    const auto& block = static_cast<const IQ4XSBlock*>(row)[sub / 16];
    const unsigned sb = (sub / 2) & 7;
    LoadQuantWords16(block.qs + sb * 16, weights.data);
    const unsigned low =
        header ? header->y >> (8 * (sb / 2)) : block.scales_l[sb / 2];
    const unsigned high = header ? header->x >> 16 : block.scales_h;
    const __half d = header ? __ushort_as_half(header->x & 65535) : block.d;
    const int code = static_cast<int>(((low >> (4 * (sb & 1))) & 15) |
                                      (((high >> (2 * sb)) & 3) << 4)) -
                     32;
    weights.scale = __half2float(d) * static_cast<float>(code);
  } else {
    const auto& block = static_cast<const IQ4NLBlock*>(row)[sub / 2];
    LoadQuantWords16(block.qs, weights.data);
    weights.scale = __half2float(block.d);
  }
  return weights;
}

// All 16 IQ4 codebook entries are integers represented exactly in FP16.
// Look up their half bits directly, avoiding signed-byte extraction and
// conversion for each weight. Scaling still uses the original FP32 product.
__device__ __forceinline__ HalfWeights
DecodeIqRaw(const RawIqWeights& weights) {
  union {
    HalfFragment f;
    uint4 u[2];
  } result;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned n = (weights.data[i] >> weights.shift) & 0x0f0f0f0fU;
    const unsigned index = n & 0x07070707U;
    const unsigned select = ((n & 0x08080808U) >> 3) * 255;
    // Low and high bytes of FP16 {-127, -104, -83, -65, -49, -35,
    // -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}, four entries per word.
    const unsigned lo0 = __builtin_amdgcn_perm(0x00806020U, 0x103080f0U, index);
    const unsigned lo1 = __builtin_amdgcn_perm(0x109050a0U, 0xc0408000U, index);
    const unsigned hi0 = __builtin_amdgcn_perm(0xc9cdd0d2U, 0xd4d5d6d7U, index);
    const unsigned hi1 = __builtin_amdgcn_perm(0x57555452U, 0x504e4a3cU, index);
    const unsigned lo = (lo0 & ~select) | (lo1 & select);
    const unsigned hi = (hi0 & ~select) | (hi1 & select);
    const unsigned c0 = __builtin_amdgcn_perm(hi, lo, 0x05010400U);
    const unsigned c1 = __builtin_amdgcn_perm(hi, lo, 0x07030602U);
    result.f[4 * i] = static_cast<_Float16>(
        __fmul_rn(weights.scale, __half2float(__ushort_as_half(c0 & 65535))));
    result.f[4 * i + 1] = static_cast<_Float16>(
        __fmul_rn(weights.scale, __half2float(__ushort_as_half(c0 >> 16))));
    result.f[4 * i + 2] = static_cast<_Float16>(
        __fmul_rn(weights.scale, __half2float(__ushort_as_half(c1 & 65535))));
    result.f[4 * i + 3] = static_cast<_Float16>(
        __fmul_rn(weights.scale, __half2float(__ushort_as_half(c1 >> 16))));
  }
  return {result.u[0], result.u[1]};
}

template<gufo::core::GgmlType Type>
__device__ __forceinline__ HalfWeights LoadIqHalf(const void* row,
                                                  unsigned sub) {
  return DecodeIqRaw(LoadIqRaw<Type>(row, sub));
}

enum class HalfEpilogue { kStore, kSwiGLU, kGateUp, kResidual, kSplitKStore };
// Token operand layout. kRows: row-major FP16 [tokens][k] (or input_stride).
// kFragments: fragment-major (half_fragments.hpp), staged through LDS like
// kRows. kRegisters: fragment-major, each wave holds its token fragments in
// registers. With either fragment-major input, FP16 epilogue outputs (kSwiGLU,
// kGateUp) are written fragment-major too.
enum class HalfTokens { kRows, kFragments, kRegisters };

// FP32 accumulation over FP16 operands in K16 order. EXL3 replaces the GGUF
// producer with trellis [k/16][m/16][TileDwords], one weight subtile per entry.
// Its epilogue applies svh * H(acc) by 128-channel segment in the dead LDS.
// Complete covers K for plain FP16 and the full tiles for quantized weights.
// kRegisters: each wave holds its WTS token fragments in registers, loaded one
// stage ahead; only weights pass through LDS, double-buffered with one
// LDS-only barrier per stage.
template<int BM, int BN, int WM, int WN, gufo::core::GgmlType Type,
         HalfEpilogue Epilogue, bool Complete = false,
         gufo::core::GgmlType UpType = Type, int TrellisBits = 0,
         int Batching = 0, int StageK = 4,
         HalfTokens Tokens = HalfTokens::kRows>
__launch_bounds__(WM * WN * 32) __global__ void HalfPrefillGemmKernel(
    const void* __restrict__ w, const short* __restrict__ x,
    float* __restrict__ y, int batch, int m, int k,
    const float* __restrict__ gate, const void* __restrict__ up = nullptr,
    const std::int32_t* __restrict__ row_exponents = nullptr,
    unsigned group_shift = 3, std::size_t input_stride = 0,
    std::size_t output_stride = 0, int slice_steps = 0) {
  constexpr bool Trellis = TrellisBits > 0;
  constexpr bool Plain = !Trellis && Type == core::GgmlType::kF16;
  constexpr bool FullTile = Complete && !Plain, WholeK16 = !Plain || Complete;
  constexpr bool SplitK = Epilogue == HalfEpilogue::kSplitKStore;
  static_assert(!SplitK || (Plain && Complete));
  constexpr bool Paired = Epilogue == HalfEpilogue::kGateUp;
  constexpr bool Mixed = Paired && Type != UpType;
  constexpr bool UpRaw = UpType == gufo::core::GgmlType::kQ4_K ||
                         UpType == gufo::core::GgmlType::kQ5_K;
  static_assert(StageK == 2 || StageK == 4);
  constexpr bool TokenFragments = Tokens == HalfTokens::kRegisters;
  constexpr bool FragmentInput = Tokens != HalfTokens::kRows;
  static_assert(!FragmentInput || (!Trellis && !Plain && Batching == 0));
  static_assert(!TokenFragments ||
                (WM == 1 && !SplitK && Type != gufo::core::GgmlType::kIQ3_S));
  constexpr int BK = StageK, WaveSize = 32;
  // A 256-weight Q5 block spans four K64 iterations. Keep its header in
  // registers for the 256x256 Q5 kernels that benefit from this reuse.
  constexpr bool CacheQ5Header =
      BM == 256 && BN == 256 && Type == gufo::core::GgmlType::kQ5_K;
  // These IQ4_XS projections benefit from keeping packed weights until
  // LDS commit and reusing the block header.
  constexpr bool CacheIqHeader =
      BM == 256 && BN == 256 && Type == gufo::core::GgmlType::kIQ4_XS;
  // The mixed Q6 gate is qualified with the fetch-stage decoder; deferring
  // its decode changes dot-product rounding in this kernel specialization.
  constexpr int DecodeStage =
      (Type == gufo::core::GgmlType::kQ4_K ||
       Type == gufo::core::GgmlType::kQ5_K ||
       (Type == gufo::core::GgmlType::kQ6_K && !Mixed) ||
       Type == gufo::core::GgmlType::kQ8_0)
          ? 2
          : 0;
  constexpr int kThreads = WM * WN * WaveSize;
  constexpr int RS = BM / 16;
  constexpr int TS = BN / 16;
  constexpr int WRS = RS / WM;
  constexpr int WTS = TS / WN;
  constexpr int KS = 16;
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);

  constexpr int PFA = (BM * BK + kThreads - 1) / kThreads;
  constexpr int PFB = (BN * BK + kThreads - 1) / kThreads;

  __shared__ short s_a[BK][RS][16][KS];
  __shared__ short s_b[BK][TS][16][KS];
  __shared__ short s_ab[TokenFragments ? 2 : 1][BK][RS][16][KS];
  const auto weight_lds = [&](int buf) -> short (&)[BK][RS][16][KS] {
    if constexpr (TokenFragments)
      return s_ab[buf];
    else
      return s_a;
  };

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / WaveSize;
  const int lane = tid % WaveSize;
  const int sl = lane & 15;
  const int wr = wave / WN;
  const int wt = wave % WN;

  unsigned row_tile = blockIdx.y, token_tile = 0;
  if constexpr (Batching == 0 || Batching == 1 || Batching == 4) {
    // Wider row groups improve input reuse for these large projections.
    // Long Q5 reductions and mixed gate/up decoders retain smaller groups.
    if constexpr (BM == 256 && BN == 256) {
      if constexpr (Type == gufo::core::GgmlType::kIQ4_XS)
        group_shift = 5;
      else if constexpr (Type == gufo::core::GgmlType::kQ5_K)
        group_shift = k <= 8192 ? 5 : 3;
    }
    const unsigned group = 1U << group_shift;
    unsigned first = (blockIdx.y >> group_shift) << group_shift,
             within = (blockIdx.y & (group - 1)) * gridDim.x + blockIdx.x,
             rows = min(group, gridDim.y - first);
    row_tile = first + within % rows;
    token_tile = within / rows;
  }
  const int r_block = row_tile * (Paired ? BM / 2 : BM),
            t_block = token_tile * BN;
  // Batching (EXL3 only): 1 = one Exl3GemmProblem per blockIdx.z (its
  // trellis, svh read through gate, FP16 rows and output); 2 = one
  // Exl3PrefillBucket per blockIdx.z of the bank in w, active while z <
  // *gate (the device count), raw inner products. Blocks past the rows exit.
  // 4 = grouped descriptors with a parent trellis stride for output slices.
  static_assert(Batching == 0 || TrellisBits > 0, "batching is EXL3 only");
  int trellis_rows = m;
  if constexpr (Batching != 0) {
    if (!exl3::BindWmmaOperand<Batching, TrellisBits, BM, BN, kThreads>(
            w, x, y, gate, up, row_exponents, batch, trellis_rows, m, k,
            t_block, r_block, tid))
      return;
  }
  int ksteps = WholeK16 ? k / KS : 1 + (k - 1) / KS;
  int first_k = 0;
  if constexpr (SplitK) {
    // One K slice of slice_steps K16 steps per blockIdx.z.
    first_k = int(blockIdx.z) * slice_steps;
    ksteps = min(ksteps, first_k + slice_steps);
  }

  Fragment acc[WRS][WTS] = {};
  // Plain F16 sums K in slices of slice_steps K16 steps (0: one slice):
  // each slice accumulates from zero and joins the running total at its end,
  // in slice order. -0 + x == x for every x, so the first slice's sum passes
  // unchanged, and a split launch (one slice per block, added in order by
  // the caller) gives the same bits as one block over all of K.
  [[maybe_unused]] Fragment total[Plain ? WRS : 1][Plain ? WTS : 1];
  if constexpr (Plain) {
#pragma unroll
    for (int i = 0; i < WRS; ++i)
#pragma unroll
      for (int j = 0; j < WTS; ++j)
        total[i][j] = Fragment(-0.F);
  }

  // Hoisted 64-bit row bases, clamped so an out-of-range row reads row m-1 and
  // is masked out at the store instead of branching in the K loop.
  const std::uint8_t* w_row[PFA];
  const std::size_t row_bytes = Type == core::GgmlType::kF16
                                    ? std::size_t(k) * sizeof(short)
                                    : gufo::hip::QuantRowBytes(Type, k);
  const std::size_t up_row_bytes = gufo::hip::QuantRowBytes(UpType, k);
  if constexpr (!Trellis) {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int physical_row = ((p * kThreads) + tid) / BK;
      const int r =
          r_block + (Paired ? (physical_row / 32) * 16 + physical_row % 16
                            : physical_row);
      const void* source = Paired && physical_row % 32 >= 16 ? up : w;
      w_row[p] =
          static_cast<const std::uint8_t*>(source) +
          (static_cast<std::size_t>((FullTile || r < m) ? r : (m - 1)) *
           (Mixed && physical_row % 32 >= 16 ? up_row_bytes : row_bytes));
    }
  }
  // Trellis producer: lane L decodes positions 8L .. 8L + 7 of a tile
  // (src/core/quant/exl3/trellis.hpp), TPW tiles per wave and stage.
  constexpr int kTrellisK = Trellis ? TrellisBits : 1;
  constexpr int TPW = (BK * RS) / (WM * WN);
  static_assert(!Trellis || ((BK * RS) % (WM * WN) == 0 && !Paired));
  [[maybe_unused]] const exl3::LaneWindow lw = [&] {
    if constexpr (Trellis)
      return exl3::MakeLaneWindow<kTrellisK>(lane);
    else
      return exl3::LaneWindow{};
  }();
  struct TrellisRaw {
    std::uint32_t d0, d1, d2;
  };
  TrellisRaw traw[Trellis ? TPW : 1];
  const short* x_row[PFB];
#pragma unroll
  for (int p = 0; p < PFB; ++p) {
    const int t = t_block + (((p * kThreads) + tid) / BK);
    const auto row =
        static_cast<std::size_t>((FullTile || t < batch) ? t : (batch - 1));
    // A fragment-major row starts at its fragment, lane row times 8 halves.
    x_row[p] = x + (FragmentInput ? HalfFragmentOffset(row, 0, k)
                                  : row * (Plain ? input_stride : k));
  }

  uint4 rb[PFB][2], headers[PFA];
  uint2 iq_headers[PFA];
  RawIqWeights raw_iq[PFA];
  struct NoRaw {};
  using GateRaw = std::conditional_t<DecodeStage == 2, RawWeights<Type>, NoRaw>;
  using UpRawWeights =
      std::conditional_t<Mixed && UpRaw, RawWeights<UpType>, NoRaw>;
  struct SplitOperand {
    uint4 ra[2];
    GateRaw raw;
    UpRawWeights up;
  };
  // A thread's weight rows are all gate rows or all up rows: row % 32 is
  // (tid / BK) % 32 for every p. Its gate and up operands share registers.
  union SharedOperand {
    __device__ SharedOperand() {}
    uint4 ra[2];
    GateRaw raw;
    UpRawWeights up;
  };
  static_assert(!Mixed || (kThreads / BK) % 32 == 0);
  std::conditional_t<Mixed, SharedOperand, SplitOperand> op[PFA];
  const auto fetch_iq = [&](int p, int kk) {
    if ((kk & 12) == 0)
      __builtin_memcpy(
          &iq_headers[p],
          reinterpret_cast<const IQ4XSBlock*>(w_row[p]) + unsigned(kk) / 16, 8);
    raw_iq[p] = LoadIqRaw<gufo::core::GgmlType::kIQ4_XS>(w_row[p], unsigned(kk),
                                                         &iq_headers[p]);
  };
  const auto fetch_raw = [&]<core::GgmlType Format>(int p, int kk) {
    if constexpr (CacheQ5Header && Format == core::GgmlType::kQ5_K) {
      if ((kk & (16 - BK)) == 0)
        __builtin_memcpy(
            &headers[p],
            reinterpret_cast<const Q5KBlock*>(w_row[p]) + unsigned(kk) / 16,
            sizeof(headers[p]));
      return LoadRaw<Format>(w_row[p], kk, &headers[p]);
    } else
      return LoadRaw<Format>(w_row[p], kk);
  };
  const auto fetch_up = [&](int p, int kk) {
    if constexpr (Mixed) {
      if constexpr (UpRaw)
        op[p].up = fetch_raw.template operator()<UpType>(p, kk);
      else if constexpr (UpType == gufo::core::GgmlType::kIQ4_XS ||
                         UpType == gufo::core::GgmlType::kIQ4_NL) {
        const auto packed = LoadIqHalf<UpType>(w_row[p], unsigned(kk));
        op[p].ra[0] = packed.low;
        op[p].ra[1] = packed.high;
      } else {
        gufo::hip::QuantSub16 q;
        gufo::hip::DecodeQuantSub16<true>(UpType, w_row[p], kk, q);
        const auto packed =
            __builtin_bit_cast(HalfWeights, DecodeHalfAffine<true>(q));
        op[p].ra[0] = packed.low;
        op[p].ra[1] = packed.high;
      }
    }
  };
  const auto fetch = [&](int ks0) {
    if constexpr (Trellis) {
      const auto* base = static_cast<const std::uint32_t*>(w);
#pragma unroll
      for (int i = 0; i < TPW; ++i) {
        const int t = wave * TPW + i, ks = t / RS, rt = t % RS;
        const std::uint32_t* tile =
            base + (static_cast<std::size_t>(ks0 + ks) * (trellis_rows / 16) +
                    (r_block / 16) + rt) *
                       exl3::TileDwords(kTrellisK);
        traw[i] = {tile[lw.o0], tile[lw.o1], tile[lw.o2]};
      }
    } else {
#pragma unroll
      for (int p = 0; p < PFA; ++p) {
        const int idx = p * kThreads + tid, kk = ks0 + idx % BK;
        if (idx < BM * BK && (FullTile || kk < ksteps)) {
          if (Mixed && (idx / BK) % 32 >= 16)
            fetch_up(p, kk);
          else if constexpr (DecodeStage == 2)
            op[p].raw = fetch_raw.template operator()<Type>(p, kk);
          else if constexpr (CacheIqHeader &&
                             Type == gufo::core::GgmlType::kIQ4_XS) {
            fetch_iq(p, kk);
          } else if constexpr (Type == gufo::core::GgmlType::kIQ4_XS ||
                               Type == gufo::core::GgmlType::kIQ4_NL) {
            const auto packed = LoadIqHalf<Type>(w_row[p], unsigned(kk));
            op[p].ra[0] = packed.low;
            op[p].ra[1] = packed.high;
          } else if constexpr (Plain) {
            const auto packed = ReadHalfK16<WholeK16>(
                reinterpret_cast<const short*>(w_row[p]), kk * 16, k);
            op[p].ra[0] = packed.low;
            op[p].ra[1] = packed.high;
          } else {
            gufo::hip::QuantSub16 q;
            gufo::hip::DecodeQuantSub16<true>(Type, w_row[p], kk, q);
            const auto packed =
                __builtin_bit_cast(HalfWeights, DecodeHalfAffine<true>(q));
            op[p].ra[0] = packed.low;
            op[p].ra[1] = packed.high;
          }
        } else {
          if constexpr (CacheIqHeader)
            raw_iq[p] = {};
          op[p].ra[0] = make_uint4(0, 0, 0, 0);
          op[p].ra[1] = make_uint4(0, 0, 0, 0);
          if (Mixed && (idx / BK) % 32 >= 16) {
            fetch_up(p, kk);
            if constexpr (Mixed && UpRaw)
              op[p].up = {};
          } else if constexpr (DecodeStage == 2)
            op[p].raw = {};
        }
      }
    }
    if constexpr (TokenFragments)
      return;
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int idx = p * kThreads + tid, kk = ks0 + idx % BK;
      if constexpr (Batching == 3) {
        // Keep the complete final live WMMA subtile, including its padding.
        if (t_block + ((idx / BK) / 16) * 16 >= batch)
          continue;
      }
      // Trellis K is 128-aligned. Token rows can still have a tail.
      if (idx < BN * BK && (FullTile || Trellis || kk < ksteps)) {
        const auto packed = [&]() {
          if constexpr (Plain)
            return ReadHalfK16<WholeK16>(x_row[p], kk * 16, k);
          if constexpr (FragmentInput) {
            const auto* src = reinterpret_cast<const uint4*>(
                x_row[p] + std::size_t(kk) * 256);
            return HalfWeights{src[0], src[16]};
          }
          const auto* src =
              reinterpret_cast<const uint4*>(x_row[p] + std::size_t(kk) * 16);
          return HalfWeights{src[0], src[1]};
        }();
        rb[p][0] = packed.low;
        rb[p][1] = packed.high;
      } else {
        rb[p][0] = make_uint4(0, 0, 0, 0);
        rb[p][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  const auto commit_up = [&](int p, short* dst, int row) {
    if constexpr (Mixed) {
      if constexpr (UpRaw) {
        const auto q =
            DecodeRaw<UpType, (CacheQ5Header &&
                               UpType == core::GgmlType::kQ5_K)>(op[p].up);
        const auto packed =
            __builtin_bit_cast(HalfWeights, DecodeHalfAffine<true>(q));
        StoreSwizzled(dst, packed.low, packed.high, row);
      } else {
        StoreSwizzled(dst, op[p].ra[0], op[p].ra[1], row);
      }
    }
  };
  const auto commit = [&](int buf) {
    if constexpr (Trellis) {
      const unsigned pair_row = lane % 4, col = lane / 4;
#pragma unroll
      for (int i = 0; i < TPW; ++i) {
        const int t = wave * TPW + i, ks = t / RS, rt = t % RS;
        // Publish each decoded K pair directly to its swizzled LDS cell.
        exl3::DecodeLanePairs<kTrellisK, true>(
            traw[i].d0, traw[i].d1, traw[i].d2, lw.shift,
            [&](unsigned pair, exl3::Half2 value) {
              const unsigned row = rt * 16 + col + 8 * (pair / 2);
              const unsigned placed = row ^ (ks & 3);
              const unsigned group = (pair ^ row ^ (row >> 2)) & 1;
              auto* dst = reinterpret_cast<exl3::Half2*>(
                  &s_a[ks][placed / 16][placed % 16][0]);
              dst[group * 4 + pair_row] = value;
            });
      }
    } else {
#pragma unroll
      for (int p = 0; p < PFA; ++p) {
        const int idx = p * kThreads + tid, row = idx / BK, ks = idx % BK;
        if (idx < BM * BK) {
          const int placed = (row ^ (ks & 3));
          short* dst = &weight_lds(buf)[ks][placed / 16][placed % 16][0];
          if (Mixed && row % 32 >= 16) {
            commit_up(p, dst, row);
          } else if constexpr (DecodeStage != 0) {
            const auto q =
                DecodeRaw<Type, (CacheQ5Header &&
                                 Type == core::GgmlType::kQ5_K)>(op[p].raw);
            const auto packed =
                __builtin_bit_cast(HalfWeights, DecodeHalfAffine<true>(q));
            StoreSwizzled(dst, packed.low, packed.high, row);
          } else if constexpr (CacheIqHeader &&
                               Type == gufo::core::GgmlType::kIQ4_XS) {
            const auto packed = DecodeIqRaw(raw_iq[p]);
            StoreSwizzled(dst, packed.low, packed.high, row);
          } else
            StoreSwizzled(dst, op[p].ra[0], op[p].ra[1], row);
        }
      }
    }
    if constexpr (TokenFragments)
      return;
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int idx = p * kThreads + tid, row = idx / BK, ks = idx % BK;
      if constexpr (Batching == 3) {
        // XOR(ks & 3) never crosses a 16-row subtile boundary.
        if (t_block + (row / 16) * 16 >= batch)
          continue;
      }
      if (idx < BN * BK) {
        const int placed = (row ^ (ks & 3));
        short* dst = &s_b[ks][placed / 16][placed % 16][0];
        StoreSwizzled(dst, rb[p][0], rb[p][1], row);
      }
    }
  };
  if constexpr (TokenFragments) {
    // Fragment f (16 tokens) at K16 step s: 512 contiguous bytes, halves
    // K0-7 and K8-15 of its 16 rows. Lane sl reads its row's 32 bytes.
    static_assert(BK == 4 && WholeK16);
    const std::size_t frag_stride = std::size_t(k / KS) * 256;
    const int last_frag = (batch - 1) / 16;
    const short* x_frag[WTS];
#pragma unroll
    for (int j = 0; j < WTS; ++j)
      x_frag[j] = x +
                  std::size_t(min(t_block / 16 + wt * WTS + j, last_frag)) *
                      frag_stride +
                  sl * 8;
    // Two K16 steps of token fragments in flight: a four-step ring reaches
    // 256 VGPRs and spills with the K-quant decoders (C01c).
    constexpr int Ring = 2;
    HalfFragment tokens[Ring][WTS];
    const auto load_tokens = [&](int kk, int slot) {
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const auto* src =
            reinterpret_cast<const uint4*>(x_frag[j] + std::size_t(kk) * 256);
        union {
          HalfFragment f;
          uint4 q[2];
        } bits;
        bits.q[0] = src[0];
        bits.q[1] = src[16];
        tokens[slot][j] = bits.f;
      }
    };
    fetch(0);
#pragma unroll
    for (int ks = 0; ks < Ring; ++ks)
      load_tokens(ks, ks);
    commit(0);
    SyncLds();
    const int stages = ksteps / BK;
    for (int stage = 0; stage < stages; ++stage) {
      // Straight-line stages: the last one reloads itself instead of
      // branching, so the LDS commit never waits for the loads just issued.
      const int next = min(stage + 1, stages - 1) * BK, buf = stage & 1;
      fetch(next);
#pragma unroll
      for (int ks = 0; ks < BK; ++ks) {
#pragma unroll
        for (int i = 0; i < WRS; ++i) {
          const HalfFragment a =
              LoadSwizzled(&s_ab[buf][ks][i][sl ^ (ks & 3)][0]);
#pragma unroll
          for (int j = 0; j < WTS; ++j)
            acc[i][j] =
                gemm::Accumulate<false>(tokens[ks % Ring][j], a, acc[i][j]);
        }
        // Step ks + Ring: later in this stage, or early in the next.
        load_tokens(
            ks + Ring < BK ? stage * BK + ks + Ring : next + ks + Ring - BK,
            ks % Ring);
        // Keep each reload after its step's WMMAs, not sunk to the end.
        __builtin_amdgcn_sched_barrier(0);
      }
      commit(buf ^ 1);
      SyncLds();
    }
  } else
    fetch(first_k);
  for (int ks0 = first_k; !TokenFragments && ks0 < ksteps; ks0 += BK) {
    commit(0);
    __syncthreads();
    if (ks0 + BK < ksteps)
      fetch(ks0 + BK);
#pragma unroll
    for (int ks = 0; ks < BK; ++ks) {
      HalfFragment a[WRS];
#pragma unroll
      for (int i = 0; i < WRS; ++i) {
        a[i] = LoadSwizzled(&s_a[ks][(wr * WRS) + i][sl ^ (ks & 3)][0]);
      }
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        // Expert buckets: 16-token subtiles wholly past the bucket's rows
        // hold only padding; skip their WMMAs (wave-uniform; no live
        // output's reduction changes).
        if constexpr (Batching == 2 || Batching == 3) {
          if (t_block + (wt * WTS + j) * 16 >= batch)
            continue;
        }
        const HalfFragment b =
            LoadSwizzled(&s_b[ks][(wt * WTS) + j][sl ^ (ks & 3)][0]);
#pragma unroll
        for (int i = 0; i < WRS; ++i) {
          if constexpr (Type == gufo::core::GgmlType::kIQ3_S)
            acc[i][j] = gemm::Accumulate<false>(a[i], b, acc[i][j]);
          else
            acc[i][j] = gemm::Accumulate<false>(b, a[i], acc[i][j]);
        }
      }
    }
    if constexpr (BM == 256 && BN == 256 &&
                  Type == gufo::core::GgmlType::kIQ4_XS) {
      // Interleave LDS reads with WMMA after IQ4 decoding.
      __builtin_amdgcn_iglp_opt(0);
    }
    if constexpr (Trellis && (Batching <= 1 || Batching == 4) && BM == 256 &&
                  BN == 256) {
      // Dense X3, including grouped projections: interleave LDS reads and
      // WMMA without changing the per-output K16 accumulation order.
      __builtin_amdgcn_iglp_opt(0);
    }
    if constexpr (Plain) {
      const int next = ks0 + BK;
      if (next >= ksteps || (slice_steps && next % slice_steps == 0)) {
#pragma unroll
        for (int i = 0; i < WRS; ++i)
#pragma unroll
          for (int j = 0; j < WTS; ++j) {
#pragma clang fp contract(off) reassociate(off)
            total[i][j] = total[i][j] + acc[i][j];
            acc[i][j] = Fragment(0.F);
          }
      }
    }
    __syncthreads();
  }
  if constexpr (Plain) {
#pragma unroll
    for (int i = 0; i < WRS; ++i)
#pragma unroll
      for (int j = 0; j < WTS; ++j)
        acc[i][j] = total[i][j];
  }

  // Orient WMMA output as [token][row] for coalesced direct stores. IQ3_S
  // keeps the original orientation and LDS transpose, which is faster for
  // its decoder's register schedule.
  // FP16 outputs are the next GEMM's tokens, in this launch's token layout.
  const auto half_index = [&](int token, int row) {
    return FragmentInput ? HalfFragmentOffset(token, row, m)
                         : std::size_t(token) * m + row;
  };
  const auto store = [&](int token, int row, float value) {
    const std::size_t index =
        std::size_t(token) * (Plain ? output_stride : m) + row;
    if constexpr (Epilogue == HalfEpilogue::kSwiGLU) {
      const float g = gate[index];
      const float sig = activation::GatedValue(1.0F, g);
      reinterpret_cast<__half*>(y)[half_index(token, row)] =
          RoundActivation(__fmul_rn(g * sig, value));
    } else if constexpr (Epilogue == HalfEpilogue::kResidual) {
      // Add only after the dot product, preserving the FP32 residual link.
      y[index] = __fadd_rn(y[index], value);
    } else if constexpr (SplitK) {
      // y holds one [batch][m] partial per K slice; the caller adds them in
      // slice order.
      y[std::size_t{blockIdx.z} * std::size_t(batch) * m + index] = value;
    } else
      y[index] = value;
  };
  const int hi = lane / 16;
  if constexpr (Batching == 3) {
    // FP16 raw inner products: unscaled by the row's power of two (exact),
    // then rounded once.
#pragma unroll
    for (int j = 0; j < WTS; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int token = t_block + (wt * WTS + j) * 16 + 2 * l + hi;
        if (token >= batch)
          continue;
        float scale = 1.0F;
        if (row_exponents != nullptr) {
          const int e = row_exponents[token];
          if (e > 0)
            scale = __builtin_bit_cast(float, unsigned(127 - e) << 23);
        }
#pragma unroll
        for (int i = 0; i < WRS; ++i) {
          const int row = r_block + (wr * WRS + i) * 16 + sl;
          reinterpret_cast<__half*>(
              y)[static_cast<std::size_t>(token) * m + row] =
              __float2half_rn(acc[i][j][l] * scale);
        }
      }
    }
    return;
  } else if constexpr (Batching == 2) {
    // Raw inner products, [token][row] (no H, no svh): acc[i][j][l] is
    // weight row (wr * WRS + i) * 16 + sl, token (wt * WTS + j) * 16 + 2l +
    // hi of the block.
#pragma unroll
    for (int i = 0; i < WRS; ++i) {
      const int row = r_block + (wr * WRS + i) * 16 + sl;
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int token = t_block + (wt * WTS + j) * 16 + 2 * l + hi;
          if (token < batch)
            y[static_cast<std::size_t>(token) * m + row] = acc[i][j][l];
        }
      }
    }
    return;
  } else if constexpr (Trellis) {
    // y = svh * H(acc) per 128-channel segment using the decode epilogue. The
    // block owns whole segments; tokens are staged in the dead s_a tile, Stage
    // at a time.
    static_assert(BM % 128 == 0 && WTS % 2 == 0);
    constexpr int Stage = static_cast<int>(sizeof(s_a) / sizeof(float)) / BM;
    constexpr int TilesPerStage = Stage / 16;
    static_assert(Stage % 16 == 0 && (WTS * 16) % Stage == 0);
    float* c = reinterpret_cast<float*>(&s_a[0][0][0][0]);
    for (int pass = 0; pass < BN / Stage; ++pass) {
      const int owner = pass / (WTS / TilesPerStage);
      const int j0 = (pass % (WTS / TilesPerStage)) * TilesPerStage;
      if (wt == owner) {
#pragma unroll
        for (int i = 0; i < WRS; ++i) {
#pragma unroll
          for (int j = 0; j < WTS; ++j) {
            if (j < j0 || j >= j0 + TilesPerStage)
              continue;
            const int row = (wr * WRS + i) * 16 + sl;
#pragma unroll
            for (int l = 0; l < 8; ++l)
              c[((j - j0) * 16 + 2 * l + hi) * BM + row] = acc[i][j][l];
          }
        }
      }
      __syncthreads();
      for (int item = wave; item < Stage * (BM / 128); item += WM * WN) {
        const int t = item / (BM / 128), seg = item % (BM / 128);
        const int token = t_block + pass * Stage + t;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          v[j] = c[t * BM + seg * 128 + lane * 4 + j];
        if (FullTile || token < batch) {
          const int row = r_block + seg * 128 + lane * 4;
          exl3::RestoreOutputValues(
              v, static_cast<unsigned>(lane),
              reinterpret_cast<const _Float16*>(gate) + row);
          float* dst = y + static_cast<std::size_t>(token) * m + row;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float value = v[j];
            if constexpr (Epilogue == HalfEpilogue::kResidual)
              dst[j] = __fadd_rn(dst[j], value);
            else
              dst[j] = value;
          }
        }
      }
      __syncthreads();
    }
    return;
  }
  if constexpr (Paired) {
    static_assert(WRS % 2 == 0 && Type != gufo::core::GgmlType::kIQ3_S);
    // Adjacent 16-row fragments hold gate and up for the same logical rows.
    // One wave owns both accumulators, so no intermediate store or exchange
    // between waves is needed.
#pragma unroll
    for (int i = 0; i < WRS; i += 2) {
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const int row = r_block + (wr * (WRS / 2) + i / 2) * 16 + sl;
        const int t0 = t_block + (wt * WTS + j) * 16;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int token = t0 + 2 * l + hi;
          if (FullTile || (row < m && token < batch)) {
            const float g = acc[i][j][l], u = acc[i + 1][j][l];
            const float sig = activation::GatedValue(1.0F, g);
            reinterpret_cast<__half*>(y)[half_index(token, row)] =
                RoundActivation(__fmul_rn(g * sig, u));
          }
        }
      }
    }
  } else if constexpr (Type != gufo::core::GgmlType::kIQ3_S) {
#pragma unroll
    for (int i = 0; i < WRS; ++i) {
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const int row = r_block + ((wr * WRS + i) * 16) + sl;
        const int t0 = t_block + ((wt * WTS + j) * 16);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int token = t0 + 2 * l + hi;
          if (FullTile || (row < m && token < batch))
            store(token, row, acc[i][j][l]);
        }
      }
    }
  } else {
    __syncthreads();
    constexpr int Slots =
        (sizeof(s_a) >= sizeof(s_b) ? sizeof(s_a) : sizeof(s_b)) / (256 * 4);
    static_assert(Slots >= WM * WN);
    float* scratch = (sizeof(s_a) >= sizeof(s_b)
                          ? reinterpret_cast<float*>(&s_a[0][0][0][0])
                          : reinterpret_cast<float*>(&s_b[0][0][0][0])) +
                     (wave * 256);

#pragma unroll
    for (int i = 0; i < WRS; ++i) {
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
#pragma unroll
        for (int l = 0; l < 256 / WaveSize; ++l) {
          scratch[(sl * 16) + ((WaveSize / 16) * l) + hi] = acc[i][j][l];
        }
        __builtin_amdgcn_wave_barrier();
        const int r0 = r_block + (((wr * WRS) + i) * 16);
        const int t0 = t_block + (((wt * WTS) + j) * 16);
        if (t0 + 16 <= batch && r0 + 16 <= m) {
#pragma unroll
          for (int s = 0; s < 256 / WaveSize; ++s) {
            const int flat = (s * WaveSize) + lane;
            store(t0 + (flat >> 4), r0 + (flat & 15), scratch[flat]);
          }
        } else {
#pragma unroll
          for (int s = 0; s < 256 / WaveSize; ++s) {
            const int flat = (s * WaveSize) + lane;
            const int tok = t0 + (flat >> 4);
            const int r = r0 + (flat & 15);
            if (tok < batch && r < m)
              store(tok, r, scratch[flat]);
          }
        }
        __builtin_amdgcn_wave_barrier();
      }
    }
  }
}

}  // namespace
}  // namespace gufo::hip
