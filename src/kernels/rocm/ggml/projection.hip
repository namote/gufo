#include <limits>
#include <type_traits>

#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/ggml/dispatch.hpp"
#include "src/kernels/rocm/ggml/grouped.hpp"
#include "src/kernels/rocm/ggml/projection.hpp"
#include "src/kernels/rocm/moe/dispatch.hpp"
#include "src/kernels/rocm/moe/formats.hpp"
#include "src/kernels/rocm/moe/mapped_dot.hpp"
#include "src/kernels/rocm/moe/plain.hpp"
#include "src/kernels/rocm/moe/shape.hpp"
#include "src/kernels/rocm/w8a8/direct_gemm.hpp"
#include "src/kernels/rocm/w8a8/packed_gemm.hpp"

namespace gufo::hip::ggml {
namespace {
using Type = core::GgmlType;
using w8a8::Words;

// Retain a compile-time format through the row and sub-block decoders.
template<Type Format>
struct WeightFormat {
  static constexpr Type kFormat = Format;
  __host__ __device__ constexpr operator Type() const { return Format; }
};

using moe::MappedProjection;

// Formats whose one-row lane order walks K32 units (DirectRows::StripeDots).
template<class Weight>
constexpr bool kRowStripe = false;
template<Type Format>
constexpr bool kRowStripe<WeightFormat<Format>> =
    Format == Type::kQ8_0 || Format == Type::kQ4_K || Format == Type::kQ5_K;

struct PackedRows {
  const w8a8::Q8_1Block* x;
  template<class Format>
  static constexpr bool kAffine =
      Format{} == Type::kQ4_K || Format{} == Type::kQ5_K;

  // Grouped multi-token rows (MappedProjection::StagedBytes) stage every
  // token's input once per block in LDS (w8a8::StageInput).
  template<unsigned Tokens>
  __host__ __device__ static std::size_t StagedBytes(unsigned k) {
    return w8a8::StagedInputLds(Tokens, k / 32);
  }

  template<unsigned Products, class Format, unsigned Tokens>
    requires(Products == 1 ? Tokens == 1 || Format{} != Type::kQ8_0
                           : kAffine<Format>)
  __device__ void Dots(Format type, const void* w, const void* paired,
                       std::size_t row, unsigned k,
                       const unsigned (&token)[Tokens], unsigned count,
                       std::size_t ldx, float (&sums)[2][Tokens]) const {
    const std::size_t stride = ldx / 32;
    if constexpr (Format{} == Type::kQ8_0) {
      w8a8::PackedRowDot<1>(static_cast<const Q8_0Block*>(w) + row * (k / 32),
                            w8a8::PackedInput{x, stride}, token[0], 1, k / 32,
                            sums[0]);
      return;
    } else {
      DotsFrom<Products>(
          [&](unsigned t, unsigned b, unsigned half, Words& v, __half2& ds) {
            const auto& block = x[std::size_t(token[t]) * stride + b];
            __builtin_memcpy(&v, block.qs + half * 16, sizeof(v));
            ds = block.ds;
          },
          type, w, paired, row, k, count, sums);
    }
  }

  // Dots over the token inputs (input row source(t) of slot t) staged by
  // the whole block; a wave whose row is past the matrix (active false) only
  // stages.
  template<unsigned Products, class Format, unsigned Tokens, class Source>
    requires(Products == 1 && Tokens > 1 && Format{} != Type::kQ8_0)
  __device__ void StagedDots(Format type, const void* w, std::size_t row,
                             unsigned k, Source source, unsigned count,
                             std::size_t ldx, float (&sums)[2][Tokens],
                             bool active) const {
    const auto staged =
        w8a8::StageInput<Tokens>(x, ldx / 32, source, count, k / 32);
    if (active)
      DotsFrom<Products>(
          [&](unsigned t, unsigned b, unsigned half, Words& v, __half2& ds) {
            v = staged.Codes(0, t, b, 0, half);
            ds = staged.Ds(t, b);
          },
          type, w, nullptr, row, k, count, sums);
  }

  // load(t, b, half, codes, ds): token slot t's K32 block b, code half.
  template<unsigned Products, class Format, unsigned Tokens, class Load>
  __device__ void DotsFrom(Load load, Format type, const void* w,
                           const void* paired, std::size_t row, unsigned k,
                           unsigned count, float (&sums)[2][Tokens]) const {
    const auto lane = threadIdx.x % 32;
    const auto offset = row * QuantRowBytes(type, k);
    const auto* weights = static_cast<const uint8_t*>(w) + offset;
    const auto add = [&](unsigned j, const auto&... weights) {
#pragma clang fp reassociate(off) contract(off)
      constexpr unsigned halves = sizeof...(weights);
      const QuantSub16* decoded[]{weights...};
      // Every slot loads before the first dot so the token reads overlap; a
      // slot past count reads a valid row (staged: an unwritten in-bounds LDS
      // slot) and skips its math.
      Words v[Tokens][halves];
      __half2 ds[Tokens][halves];
#pragma unroll
      for (unsigned t = 0; t < Tokens; ++t)
#pragma unroll
        for (unsigned h = 0; h < halves; ++h)
          load(t, j / 2 + h, j % 2, v[t][h], ds[t][h]);
      if constexpr (halves == 2 || Tokens > 1)
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (unsigned t = 0; t < Tokens; ++t) {
        if (t >= count)
          continue;
#pragma unroll
        for (unsigned h = 0; h < halves; ++h) {
          const auto scale = __low2float(ds[t][h]);
#pragma unroll
          for (unsigned p = 0; p < Products; ++p) {
            const auto& weight = decoded[h][p];
            const int dot =
                w8a8::PackedDot16(__builtin_bit_cast(Words, weight.w), v[t][h]);
            auto& sum = sums[p][t];
            sum = __builtin_fmaf(weight.scale * scale, dot, sum);
            if (j % 2 == 0 && weight.offset != 0)
              sum = __builtin_fmaf(-weight.offset, __high2float(ds[t][h]), sum);
          }
        }
      }
    };
    if constexpr (kAffine<Format>) {
      const auto* peer =
          paired ? static_cast<const uint8_t*>(paired) + offset : nullptr;
      ForAffineStrips<Format{}, Products>(weights, k, lane, add, peer);
    } else if constexpr (Format{} == Type::kQ6_K) {
      ForQ6Strips(weights, k, lane, [&](const QuantSub16& weight, unsigned j) {
        add(j, &weight);
      });
    } else {
      ForQuantSub16<Format{}>(
          weights, k, lane,
          [&](unsigned j, const auto& weight) { add(j, &weight); });
    }
#pragma unroll
    for (unsigned p = 0; p < Products; ++p)
#pragma unroll
      for (unsigned t = 0; t < Tokens; ++t)
        if (t < count)
          sums[p][t] = WaveSum(sums[p][t]);
  }

  template<class Format>
  __device__ float Dot(Format type, const void* w, std::size_t row, unsigned k,
                       unsigned token, std::size_t ldx) const {
    float sums[2][1]{};
    Dots<1>(type, w, nullptr, row, k, {token}, 1, ldx, sums);
    return sums[0][0];
  }
};

// moe kPackedPair (the wide decode batch's paired routed gate/up) lists
// exactly the formats with this multi-token paired packed dot, so a format
// added to kAffine cannot be left on the per-slab route unnoticed.
template<Type... Formats>
constexpr bool PackedPairMatchesDots() {
  return ((PackedRows::kAffine<WeightFormat<Formats>> ==
           moe::Supports(moe::kPackedPair, {Formats, 256, 256, 2, true})) &&
          ...);
}
static_assert(PackedPairMatchesDots<
              Type::kF32, Type::kF16, Type::kQ4_0, Type::kQ4_1, Type::kQ5_0,
              Type::kQ5_1, Type::kQ8_0, Type::kQ8_1, Type::kQ2_K, Type::kQ3_K,
              Type::kQ4_K, Type::kQ5_K, Type::kQ6_K, Type::kQ8_K,
              Type::kIQ2_XXS, Type::kIQ4_NL, Type::kIQ3_S, Type::kIQ4_XS,
              Type::kI32, Type::kBF16>());

template<class X>
struct DirectRows {
  const X* x;
  // Formats whose one-row lane order (QuantWarpBlockDot) walks K32 units:
  // Q8_0 blocks, Q4_K/Q5_K strips. A wave owns Stripe output rows of one
  // input row; each lane loads its unit's inputs once for all of them and
  // adds every row's unit in the one-row order. With at most 16 units a row
  // fits in half a wave: lanes 16-31 take the odd rows, and the half-wave
  // sum first adds the +0 the empty upper lanes add in the one-row sum.
  template<unsigned Stripe, class Format, unsigned Tokens>
    requires(kRowStripe<Format>)
  __device__ void StripeDots(Format type, const void* w, std::size_t row,
                             unsigned k, const unsigned (&token)[Tokens],
                             unsigned, std::size_t ldx, unsigned count,
                             float (&sums)[Stripe * Tokens]) const {
    static_assert(Tokens == 1 && Stripe % 2 == 0);
    const auto stride = QuantRowBytes(type, k);
    const auto* weights = static_cast<const char*>(w) + row * stride;
    const auto* input = x + std::size_t(token[0]) * ldx;
    const unsigned lane = threadIdx.x % 32, units = k / 32;
    const auto project = [&]<unsigned Span>() {
#pragma clang fp reassociate(off) contract(off)
      constexpr unsigned rows = Stripe * Span / 32;
      const unsigned group = lane / Span;
      float acc[rows]{};
      for (unsigned unit = lane % Span; unit < units; unit += Span) {
        X v[32];
        const unsigned first =
            Format{} == Type::kQ8_0 ? 2 * unit : AffineStripFirst(unit);
        const unsigned next = first + (Format{} == Type::kQ8_0 ? 1 : 2);
        __builtin_memcpy(v, input + first * 16, sizeof(X) * 16);
        __builtin_memcpy(v + 16, input + next * 16, sizeof(X) * 16);
#pragma unroll
        for (unsigned i = 0; i < rows; ++i) {
          const auto* source =
              weights + min(i * (32 / Span) + group, count - 1) * stride;
          if constexpr (Format{} == Type::kQ8_0) {
            acc[i] = Q8BlockStep(static_cast<const Q8_0Block*>(
                                     static_cast<const void*>(source))[unit],
                                 v, acc[i]);
          } else {
            QuantSub16 low, high;
            DecodeAffineStrip<Format{}>(source, unit, low, high);
            acc[i] = AffineSub16Step(acc[i], low, v);
            acc[i] = AffineSub16Step(acc[i], high, v + 16);
          }
        }
      }
#pragma unroll
      for (unsigned i = 0; i < rows; ++i) {
        float sum = acc[i];
        if constexpr (Span == 16)
          asm("v_add_f32 %0, 0, %0" : "+v"(sum));
        if constexpr (Format{} == Type::kQ8_0) {
          for (int offset = Span / 2; offset > 0; offset >>= 1)
            sum += __shfl_xor(sum, offset, 32);
        } else {
          sum = WaveSum<Span>(sum);
        }
        if constexpr (Span == 16) {
          sums[2 * i] = sum;
          sums[2 * i + 1] = __shfl(sum, 16, 32);
        } else {
          sums[i] = sum;
        }
      }
    };
    if (moe::HalfWaveRowStripe(k))
      project.template operator()<16>();
    else
      project.template operator()<32>();
  }
  template<class Format>
  __device__ float Dot(Format, const void* w, std::size_t row, unsigned k,
                       unsigned token, std::size_t ldx) const {
    return QuantWarpBlockDot<Format{}>(w, row, x + std::size_t(token) * ldx, k,
                                       threadIdx.x % 32);
  }
};

// Routed Q5_1 rows with F32 input (the down projection). The block owns one
// (token, expert) pair: it quantizes the pair's input once into LDS as K32
// int8 codes with an absmax/127 scale and the F32 sum of the 32 inputs
// (staging), then every wave dots its Stripe output rows against them with
// sudot4: per K32 block d * dx * dot(q, codes) + min * sum(x). A lane walks
// K32 units (the 16-lane half wave up to K512: lanes 16-31 take the odd
// rows); its first unit's weights load before the staging barrier. A row's
// sum does not depend on the stripe or the block, and AR and verify run this
// instance, so a verify row equals its AR row.
struct StagedRows {
  static constexpr bool kStaged = true;
  const float* x;
  template<unsigned Stripe, class Format, unsigned Tokens>
    requires(Format{} == Type::kQ5_1 && Tokens == 1)
  __device__ void StripeDots(Format type, const void* w, std::size_t row,
                             unsigned k, const unsigned (&token)[Tokens],
                             unsigned, std::size_t ldx, unsigned count,
                             float (&sums)[Stripe]) const {
#pragma clang fp reassociate(off) contract(off)
    static_assert(Stripe % 2 == 0);
    __shared__ Words codes[moe::kStagedUnits][2];
    __shared__ float2 scales[moe::kStagedUnits];
    const unsigned lane = threadIdx.x % 32, units = k / 32;
    const float* input = x + std::size_t(token[0]) * ldx;
    const auto stage = [&] {
      // One wave quantizes one K32 unit per step; a wave's first kAhead
      // units load before the first is reduced.
      constexpr unsigned kAhead = 4;
      const unsigned waves = blockDim.x / 32, wave = threadIdx.x / 32;
      const auto quantize = [&](unsigned unit, float v) {
        v = w8a8::Materialize(v);
        float amax = fabsf(v);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          amax = fmaxf(amax, XorLane(amax, offset));
        const float d = amax / 127.F;
        const float q =
            d == 0.F ? 0.F : fminf(127.F, fmaxf(-127.F, roundf(v / d)));
        const float sum = WaveSum(v);
        reinterpret_cast<std::int8_t*>(codes[unit])[lane] = std::int8_t(q);
        if (lane == 0)
          scales[unit] = make_float2(d, sum);
      };
      float ahead[kAhead];
#pragma unroll
      for (unsigned i = 0; i < kAhead; ++i)
        if (wave + i * waves < units)
          ahead[i] = input[(wave + i * waves) * 32 + lane];
#pragma unroll
      for (unsigned i = 0; i < kAhead; ++i)
        if (wave + i * waves < units)
          quantize(wave + i * waves, ahead[i]);
      for (unsigned unit = wave + kAhead * waves; unit < units; unit += waves)
        quantize(unit, input[unit * 32 + lane]);
      __syncthreads();
    };
    const auto stride = QuantRowBytes(type, k);
    const auto* weights = static_cast<const char*>(w) + row * stride;
    const auto project = [&]<unsigned Span>() {
      constexpr unsigned rows = Stripe * Span / 32;
      const unsigned group = lane / Span;
      quant::block_q5_1 blocks[rows];
      const auto load = [&](unsigned unit) {
#pragma unroll
        for (unsigned i = 0; i < rows; ++i)
          blocks[i] = reinterpret_cast<const quant::block_q5_1*>(
              weights + min(i * (32 / Span) + group, count - 1) * stride)[unit];
      };
      unsigned unit = lane % Span;
      if (count && unit < units)
        load(unit);
      stage();
      float acc[rows]{};
      while (count && unit < units) {
        QuantSub16 parts[rows][2];
#pragma unroll
        for (unsigned i = 0; i < rows; ++i) {
          DecodeFiveBitRow(blocks[i], 0, parts[i][0]);
          DecodeFiveBitRow(blocks[i], 1, parts[i][1]);
        }
        const unsigned current = unit;
        unit += Span;
        if (unit < units)
          load(unit);
        const float2 s = scales[current];
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
          const Words q = codes[current][h];
#pragma unroll
          for (unsigned i = 0; i < rows; ++i) {
            const auto& part = parts[i][h];
            const int dot =
                w8a8::PackedDot16(__builtin_bit_cast(Words, part.w), q);
            acc[i] = __builtin_fmaf(part.scale * s.x, float(dot), acc[i]);
            // DecodeFiveBitRow's offset is -min.
            if (h == 0)
              acc[i] = __builtin_fmaf(-part.offset, s.y, acc[i]);
          }
        }
      }
#pragma unroll
      for (unsigned i = 0; i < rows; ++i) {
        const float sum = WaveSum<Span>(acc[i]);
        if constexpr (Span == 16) {
          sums[2 * i] = sum;
          sums[2 * i + 1] = __shfl(sum, 16, 32);
        } else {
          sums[i] = sum;
        }
      }
    };
    if (moe::HalfWaveRowStripe(k))
      project.template operator()<16>();
    else
      project.template operator()<32>();
  }
};

// Expert-sorted packed Q8_1 routed down projection for Q5_1 and Q8_0.
// Eight waves per block process eight consecutive expert-sorted slots on the
// same RowsPerWave output rows, keeping shared expert weights hot in L1/MALL
// with zero LDS and zero barriers. When Span == 16 (k <= 512), lanes 0..15 and
// 16..31 compute distinct rows so every lane stays active.
template<Type Format, unsigned RowsPerWave, unsigned Span = 32>
__global__ __launch_bounds__(256) void PackedExpertDown(
    const void* __restrict__ w, const w8a8::Q8_1Block* __restrict__ x,
    float* __restrict__ y, unsigned m, unsigned k, Rows map) {
#pragma clang fp reassociate(off) contract(off)
  static_assert(Format == Type::kQ5_1 || Format == Type::kQ8_0);
  static_assert(Span == 16 || Span == 32);
  static_assert(Span == 32 || RowsPerWave % 2 == 0);
  constexpr unsigned kLaneRows = Span == 16 ? RowsPerWave / 2 : RowsPerWave;
  const unsigned lane = threadIdx.x % 32;
  const unsigned half = Span == 16 ? lane / 16 : 0;
  const unsigned hlane = Span == 16 ? lane % 16 : lane;
  const unsigned slot_idx = blockIdx.y * 8 + threadIdx.x / 32;
  const moe::Pair pair = moe::Locate(map, slot_idx);
  if (unsigned(pair.expert) >= map.experts || pair.output >= map.pairs ||
      pair.input >= map.source_rows)
    return;
  const unsigned r0 = blockIdx.x * RowsPerWave;
  const unsigned count = r0 < m ? min(RowsPerWave, m - r0) : 0;
  if (!count)
    return;
  const unsigned units = k / 32;
  const std::size_t row_bytes = QuantRowBytes(Format, k);
  const auto* wbase = static_cast<const char*>(w) +
                      (std::size_t(pair.expert) * m + r0) * row_bytes;
  const w8a8::Q8_1Block* xb = x + std::size_t(pair.input) * (map.ldx / 32);
  float acc[kLaneRows]{};
  for (unsigned unit = hlane; unit < units; unit += Span) {
    const w8a8::Q8_1Block b = xb[unit];
    Words q0, q1;
    __builtin_memcpy(&q0, b.qs, sizeof(Words));
    __builtin_memcpy(&q1, b.qs + 16, sizeof(Words));
    const float dx = __low2float(b.ds);
    const float sx = __high2float(b.ds);
#pragma unroll
    for (unsigned i = 0; i < kLaneRows; ++i) {
      const unsigned ri = min(Span == 16 ? i * 2 + half : i, count - 1);
      const char* row_ptr = wbase + ri * row_bytes;
      if constexpr (Format == Type::kQ5_1) {
        const auto blk =
            reinterpret_cast<const quant::block_q5_1*>(row_ptr)[unit];
        QuantSub16 p0, p1;
        DecodeFiveBitRow(blk, 0, p0);
        DecodeFiveBitRow(blk, 1, p1);
        const int d0 = w8a8::PackedDot16(__builtin_bit_cast(Words, p0.w), q0);
        const int d1 = w8a8::PackedDot16(__builtin_bit_cast(Words, p1.w), q1);
        acc[i] = __builtin_fmaf(p0.scale * dx, float(d0 + d1), acc[i]);
        acc[i] = __builtin_fmaf(-p0.offset, sx, acc[i]);
      } else {
        const auto blk = reinterpret_cast<const Q8_0Block*>(row_ptr)[unit];
        Words w0, w1;
        __builtin_memcpy(&w0, blk.qs, sizeof(Words));
        __builtin_memcpy(&w1, blk.qs + 16, sizeof(Words));
        const int d0 = w8a8::PackedDot16(w0, q0);
        const int d1 = w8a8::PackedDot16(w1, q1);
        acc[i] =
            __builtin_fmaf(__half2float(blk.d) * dx, float(d0 + d1), acc[i]);
      }
    }
  }
  const float scale = map.scale ? map.scale[pair.expert] : 1.F;
#pragma unroll
  for (unsigned i = 0; i < kLaneRows; ++i) {
    float val = scale * WaveSum<Span>(acc[i]);
    if (map.zero_invalid)
      val = moe::FiniteOrZero(val);
    const unsigned ri = Span == 16 ? i * 2 + half : i;
    if (hlane == 0 && ri < count)
      y[std::size_t(pair.output) * map.ldy + r0 + ri] = val;
  }
}

struct ExpertSlice {
  const void* weights;
  float* out;
  Rows map;
  unsigned start, token_count, rows;
  float scale;
  static constexpr unsigned input = 0;
  __device__ unsigned SourceToken(unsigned t) const {
    // An inactive lane still supplies a bounded fragment to its WMMA wave.
    const auto src = Source(map, start + t);
    return src < map.source_rows ? src : 0;
  }
  __device__ void Store(unsigned t, unsigned r, float v) const {
    const unsigned dst = Destination(map, start + t);
    if (dst < map.pairs && Source(map, start + t) < map.source_rows) {
      const float result = scale * v;
      out[std::size_t(dst) * map.ldy + r] =
          map.zero_invalid ? moe::FiniteOrZero(result) : result;
    }
  }
};

template<Type Format>
struct Panels {
  static constexpr bool kHalfScales =
      Format == Type::kQ6_K || Format == Type::kQ3_K;
  static constexpr bool kAffine =
      Format == Type::kQ4_K || Format == Type::kQ5_K || Format == Type::kQ5_1;
  struct Panel : w8a8::Q8Panel {
    float high_scale, offset;
  };
  __device__ const uint8_t* Row(const void* w, unsigned r, unsigned k) const {
    return static_cast<const uint8_t*>(w) +
           std::size_t(r) * QuantRowBytes(Format, k);
  }
  __device__ Panel Load(const uint8_t* row, unsigned b) const {
    QuantSub16 lo, hi;
    DecodeQuantSub16<true>(WeightFormat<Format>{}, row, 2 * b, lo);
    DecodeQuantSub16<true>(WeightFormat<Format>{}, row, 2 * b + 1, hi);
    return {{__builtin_bit_cast(Words, lo.w), __builtin_bit_cast(Words, hi.w),
             lo.scale},
            hi.scale,
            lo.offset};
  }
};

// Each non-empty expert occupies ceil(count/16) tiles. One spare grid entry
// per expert covers misaligned bucket boundaries without a host count read.
template<Type Format>
struct ExpertTiles {
  const void* weights;
  const void* other;
  float* out;
  float* second;
  Rows map;
  unsigned m;
  std::size_t row_bytes;
  __device__ auto WeightLayout() const {
    if constexpr (Format == Type::kQ8_0)
      return w8a8::Q8Weights{};
    else
      return Panels<Format>{};
  }
  __device__ ExpertSlice operator()(unsigned job) const {
    unsigned expert = 0, first = job * 16, end = map.pairs;
    if (map.offsets) {
      if (!ValidBounds(map))
        return {};
      unsigned lo = 0, hi = map.experts;
      while (lo < hi) {
        const unsigned mid = lo + (hi - lo) / 2;
        if (unsigned(map.offsets[mid]) / 16 + mid <= job)
          lo = mid + 1;
        else
          hi = mid;
      }
      if (!lo)
        return {};
      expert = lo - 1;
      const unsigned begin = map.offsets[expert];
      end = map.offsets[expert + 1];
      if (begin > end || end > map.entries)
        return {};
      first = begin + (job - (begin / 16 + expert)) * 16;
    }
    if (first >= end)
      return {};
    const unsigned r = blockIdx.y * 16;
    const auto* w = static_cast<const uint8_t*>(blockIdx.z ? other : weights);
    return {w + (std::size_t(expert) * m + r) * row_bytes,
            (blockIdx.z ? second : out) + r,
            map,
            first,
            min(16U, end - first),
            min(16U, m - r),
            map.scale ? map.scale[expert] : 1.F};
  }
};

bool Tiled(Type type, const void* w, const void* other, const void* x,
           float* out, float* second, unsigned m, unsigned k, Rows map,
           hipStream_t stream) {
  if ((map.ids && !map.offsets) || (other && !second) || map.ldx % 32)
    return false;
  const auto jobs =
      (std::size_t(map.entries) + 15) / 16 + (map.offsets ? map.experts : 0);
  if (jobs > std::numeric_limits<unsigned>::max())
    return false;
  const dim3 grid(jobs, 1 + (m - 1) / 16, other ? 2U : 1U);
  const w8a8::TileInput a{x, map.ldx / 32};
  auto launch = [&]<Type Format>() {
    w8a8::SplitQ8Gemm<4><<<grid, 128, 0, stream>>>(
        ExpertTiles<Format>{w, other, out, second, map, m,
                            QuantRowBytes(Format, k)},
        a, 0, k);
  };
  if (!VisitFormat(type, launch))
    return false;
  return hipGetLastError() == hipSuccess;
}

// The RowGemm raster of a routed launch: row blocks of Channels *
// kRowsPerWave rows, moe::RoutedRowBand rows per job and band.
template<class Projection>
Projection Raster(Projection p, unsigned jobs, unsigned m, unsigned k) {
  const unsigned channels = p.Channels(k), rows = channels * p.kRowsPerWave;
  p.band = moe::RoutedRowBand(rows);
  // The banded raster is one grid dimension of 32 * channels lanes a block.
  const std::uint64_t lanes =
      std::uint64_t{jobs} * (1 + (m - 1) / rows) * 32 * channels;
  if (lanes >= std::uint64_t{1} << 32)
    p.band = 1;
  return p;
}

template<class X>
bool Direct(Type type, const void* w, const X* x, float* y, std::size_t t,
            std::size_t m, std::size_t k, std::size_t ldx, std::size_t ldy,
            hipStream_t stream) {
  const auto block = QuantBlockQK(type);
  if (!w || !x || !y || !t || !m || !k || !block || k % block ||
      t > std::numeric_limits<unsigned>::max() ||
      m > std::numeric_limits<unsigned>::max() ||
      k > std::numeric_limits<unsigned>::max())
    return false;
  if (!ldx || t == 1)
    ldx = k;
  if (!ldy || t == 1)
    ldy = m;
  if (ldx < k || ldy < m)
    return false;
  if (type == Type::kQ8_0)
    LaunchQ8BlockGemm(w, x, y, t, m, k, ldx, ldy, stream);
  else if (type == Type::kQ8_K && ldx == k && ldy == m)
    LaunchQ8KGemm(w, x, y, t, m, k, stream);
  else {
    if constexpr (std::is_same_v<X, float>)
      if (ldx == k && ldy == m &&
          TryProjectGrouped(type, w, x, y, t, m, k, stream))
        return hipGetLastError() == hipSuccess;
    Rows map{.pairs = unsigned(t), .ldx = ldx, .ldy = ldy};
    map.source_rows = map.pairs;
    if (!VisitFormat(type, [&]<Type Format>() {
          gemm::LaunchRowMap<1>(
              MappedProjection<WeightFormat<Format>, DirectRows<X>>{
                  w, nullptr, {x}, y, nullptr, unsigned(m), map},
              t, m, k, stream);
        }))
      return false;
  }
  return hipGetLastError() == hipSuccess;
}
}  // namespace

hipError_t PrepareProjection() {
  if (auto status = PrepareGroupedProjection(); status != hipSuccess)
    return status;
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(
      &attributes,
      reinterpret_cast<const void*>(
          gemm::RowGemm<
              1, MappedProjection<WeightFormat<Type::kQ4_K>, PackedRows>>));
}

bool ProjectRows(Type type, const void* w, const float* x, float* y,
                 std::size_t t, std::size_t m, std::size_t k, std::size_t ldx,
                 std::size_t ldy, hipStream_t stream) {
  return Direct(type, w, x, y, t, m, k, ldx, ldy, stream);
}
bool ProjectRows(Type type, const void* w, const hip_bfloat16* x, float* y,
                 std::size_t t, std::size_t m, std::size_t k, std::size_t ldx,
                 std::size_t ldy, hipStream_t stream) {
  return Direct(type, w, x, y, t, m, k, ldx, ldy, stream);
}

bool ProjectIndexed(Type type, const void* w, const void* other, const void* x,
                    float* out, float* second, unsigned m, unsigned k, Rows map,
                    Input format, hipStream_t stream, unsigned compute_units) {
  const bool plain =
      type == Type::kF32 || type == Type::kF16 || type == Type::kBF16;
  const auto block = plain ? 1u : QuantBlockQK(type);
  if (!block || k % block || !w || !x || !out || (second && !other) ||
      (!map.ids && !map.offsets && map.experts != 1))
    return false;
  return moe::Dispatch(map, m, k, [&](const Rows& map) {
    // Routed rows (by expert id or sorted offsets) run in row bands.
    const auto raster = [&](auto p) {
      return map.ids || map.offsets ? Raster(p, map.entries, m, k) : p;
    };
    const auto launch = [&]<class Weight>(Weight weight, auto input) {
      using Mapping = MappedProjection<Weight, decltype(input)>;
      if constexpr (std::is_same_v<decltype(input), PackedRows> &&
                    (std::is_same_v<Weight, WeightFormat<Type::kQ5_1>> ||
                     std::is_same_v<Weight, WeightFormat<Type::kQ8_0>>)) {
        if (!other && map.offsets && map.source && map.destination &&
            map.input_divisor == 1 &&
            PackedExpertDownShape(Weight::kFormat, k, map.entries)) {
          if (moe::HalfWaveRowStripe(k)) {
            constexpr unsigned kRows = 8;
            const dim3 grid((m + kRows - 1) / kRows, (map.entries + 7) / 8);
            PackedExpertDown<Weight::kFormat, kRows, 16>
                <<<grid, 256, 0, stream>>>(w, input.x, out, m, k, map);
          } else {
            constexpr unsigned kRows = 4;
            const dim3 grid((m + kRows - 1) / kRows, (map.entries + 7) / 8);
            PackedExpertDown<Weight::kFormat, kRows, 32>
                <<<grid, 256, 0, stream>>>(w, input.x, out, m, k, map);
          }
          return;
        }
      }
      if constexpr (std::is_same_v<decltype(input), DirectRows<float>> &&
                    std::is_same_v<Weight, WeightFormat<Type::kQ5_1>>) {
        using Staged = MappedProjection<Weight, StagedRows, 4>;
        if (!other && moe::StagedRowShape(k) && m >= Staged::kRowsPerWave) {
          gemm::LaunchRowMap<1>(
              raster(Staged{w, other, {input.x}, out, second, m, map, weight}),
              map.entries, m, k, stream);
          return;
        }
      }
      if constexpr (std::is_same_v<decltype(input), DirectRows<float>> &&
                    kRowStripe<Weight>) {
        const auto stripe = [&]<unsigned Rows>() {
          const auto strip =
              raster(MappedProjection<Weight, decltype(input), Rows>{
                  w, other, input, out, second, m, map, weight});
          const auto blocks =
              1 + (m - 1) / (strip.Channels(k) * strip.kRowsPerWave);
          if (other || m < strip.kRowsPerWave ||
              !moe::RoutedRowStripeGrid(map.entries, blocks, k, compute_units))
            return false;
          gemm::LaunchRowMap<1>(strip, map.entries, m, k, stream);
          return true;
        };
        if (moe::HalfWaveRowStripe(k) ? stripe.template operator()<4>()
                                      : stripe.template operator()<2>())
          return;
      }
      const auto projection =
          raster(Mapping{w, other, input, out, second, m, map, weight});
      if constexpr (Mapping::template kRows<4>)
        if (projection.template Groups<4>()) {
          // One wave decodes a weight row once for up to eight input rows.
          const unsigned rows = map.pairs <= 4 ? 4 : 8;
          const unsigned jobs = (map.entries + rows - 1) / rows;
          if (rows == 4)
            gemm::LaunchRowMap<4>(projection, jobs, m, k, stream);
          else
            gemm::LaunchRowMap<8>(projection, jobs, m, k, stream);
          return;
        }
      if constexpr (requires { projection.template Shares<4>(); })
        if (projection.template Shares<4>()) {
          gemm::LaunchRowMap<4>(projection, map.entries, m, k, stream);
          return;
        }
      gemm::LaunchRowMap<1>(projection, map.entries, m, k, stream);
    };
    if (plain) {
      if (format != Input::kF32)
        return false;
      const moe::FloatInputs input{static_cast<const float*>(x)};
      if (type == Type::kF32)
        launch(moe::ScalarWeight<float>{}, input);
      else if (type == Type::kF16)
        launch(moe::ScalarWeight<__half>{}, input);
      else
        launch(moe::ScalarWeight<hip_bfloat16>{}, input);
      return hipGetLastError() == hipSuccess;
    }
    if (format == Input::kTiledQ8)
      return Tiled(type, w, other, x, out, second, m, k, map, stream);
    if (format != Input::kF32 && (format != Input::kPackedQ8 || map.ldx % 32))
      return false;
    return VisitFormat(
               type,
               [&]<Type Format>() {
                 if (format == Input::kF32)
                   launch(WeightFormat<Format>{},
                          DirectRows<float>{static_cast<const float*>(x)});
                 else
                   launch(WeightFormat<Format>{},
                          PackedRows{static_cast<const w8a8::Q8_1Block*>(x)});
               }) &&
           hipGetLastError() == hipSuccess;
  });
}
}  // namespace gufo::hip::ggml
