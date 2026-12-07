#include <limits>
#include <type_traits>

#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/ggml/dispatch.hpp"
#include "src/kernels/rocm/ggml/grouped.hpp"
#include "src/kernels/rocm/ggml/projection.hpp"
#include "src/kernels/rocm/moe/dispatch.hpp"
#include "src/kernels/rocm/moe/mapped_dot.hpp"
#include "src/kernels/rocm/moe/plain.hpp"
#include "src/kernels/rocm/w8a8/direct_gemm.hpp"
#include "src/kernels/rocm/w8a8/packed_gemm.hpp"

namespace gufo::hip::ggml {
namespace {
using Type = core::GgmlType;
using w8a8::Words;

// Retain a compile-time format through the row and sub-block decoders.
template<Type Format>
struct WeightFormat {
  __device__ constexpr operator Type() const { return Format; }
};

using gemm::RowGemm;
using moe::FiniteOrZero;
using moe::InputCount;
using moe::MappedProjection;
using moe::ValidBounds;

struct PackedRows {
  const w8a8::Q8_1Block* x;
  template<class Format>
  static constexpr bool kAffine =
      Format{} == Type::kQ4_K || Format{} == Type::kQ5_K;

  template<class Format, unsigned Products>
  __device__ void Dots(Format type, const void* w, const void* paired,
                       std::size_t row, unsigned k, unsigned token,
                       std::size_t ldx, float (&sums)[Products]) const {
    const auto lane = threadIdx.x % 32;
    const std::size_t stride = ldx / 32;
    if constexpr (Format{} == Type::kQ8_0) {
      w8a8::PackedRowDot(static_cast<const Q8_0Block*>(w) + row * (k / 32),
                         w8a8::PackedInput{x, stride}, token, 1, k / 32, sums);
      return;
    }
    const auto offset = row * QuantRowBytes(type, k);
    const auto* weights = static_cast<const uint8_t*>(w) + offset;
    const auto* input = x + std::size_t(token) * stride;
    const auto add = [&](const auto& decoded, unsigned j) {
      const auto& block = input[j / 2];
      Words v;
      __builtin_memcpy(&v, block.qs + (j % 2) * 16, sizeof(v));
      const auto scale = __low2float(block.ds);
#pragma unroll
      for (unsigned p = 0; p < Products; ++p) {
        const auto& weight = decoded[p];
        const int dot =
            w8a8::PackedDot16(__builtin_bit_cast(Words, weight.w), v);
        sums[p] += (weight.scale * scale) * dot;
        // Q8_1 records the scale-weighted sum of the entire K32 in ds.y.
        if (j % 2 == 0 && weight.offset != 0)
          sums[p] -= weight.offset * __high2float(block.ds);
      }
    };
    if constexpr (kAffine<Format>) {
      using Block =
          std::conditional_t<Format{} == Type::kQ4_K, Q4KBlock, Q5KBlock>;
      const auto* peer =
          paired ? static_cast<const uint8_t*>(paired) + offset : nullptr;
      ForAffineStrips<Block, Products>(weights, k, lane, add, peer);
    } else if constexpr (Format{} == Type::kQ6_K) {
      ForQ6Strips(weights, k, lane, [&](const QuantSub16& weight, unsigned j) {
        add(&weight, j);
      });
    } else {
      for (unsigned j = lane; j < k / 16; j += 32) {
        QuantSub16 weight;
        DecodeQuantSub16(type, weights, j, weight);
        add(&weight, j);
      }
    }
#pragma unroll
    for (unsigned p = 0; p < Products; ++p)
      for (int d = 16; d; d /= 2)
        sums[p] += XorLane(sums[p], d);
  }

  template<class Format>
  __device__ float Dot(Format type, const void* w, std::size_t row, unsigned k,
                       unsigned token, std::size_t ldx) const {
    float sums[1]{};
    Dots(type, w, nullptr, row, k, token, ldx, sums);
    return sums[0];
  }
  template<class Format>
    requires(kAffine<Format>)
  __device__ void DotPair(Format type, const void* w, const void* paired,
                          std::size_t row, unsigned k, unsigned token,
                          std::size_t ldx, float& gate, float& up) const {
    float sums[2]{};
    Dots(type, w, paired, row, k, token, ldx, sums);
    gate = sums[0];
    up = sums[1];
  }
};

template<class X>
struct DirectRows {
  const X* x;
  template<class Format>
  __device__ float Dot(Format, const void* w, std::size_t row, unsigned k,
                       unsigned token, std::size_t ldx) const {
    return QuantWarpBlockDot<Format{}>(w, row, x + std::size_t(token) * ldx, k,
                                       threadIdx.x % 32);
  }
};

struct ExpertSlice {
  const void* weights;
  float* out;
  Rows map;
  unsigned start, token_count, rows;
  float scale;
  static constexpr unsigned input = 0;
  __device__ unsigned Destination(unsigned t) const {
    return map.destination ? unsigned(map.destination[start + t]) : start + t;
  }
  __device__ unsigned Source(unsigned t) const {
    return map.source ? unsigned(map.source[start + t])
                      : Destination(t) / map.input_divisor;
  }
  __device__ unsigned SourceToken(unsigned t) const {
    // An inactive lane still supplies a bounded fragment to its WMMA wave.
    const auto src = Source(t);
    return src < InputCount(map) ? src : 0;
  }
  __device__ void Store(unsigned t, unsigned r, float v) const {
    const unsigned dst = Destination(t);
    if (dst < map.pairs && Source(t) < InputCount(map)) {
      const float result = scale * v;
      out[std::size_t(dst) * map.ldy + r] =
          map.zero_invalid ? FiniteOrZero(result) : result;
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
  const w8a8::TileInput<false> a{x, nullptr, map.ldx / 32};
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
    const Rows map{.pairs = unsigned(t), .ldx = ldx, .ldy = ldy};
    if (!VisitFormat(type, [&]<Type Format>() {
          RowGemm<1><<<dim3(t, 1 + (m - 1) / 8), 256, 0, stream>>>(
              MappedProjection<WeightFormat<Format>, DirectRows<X>>{
                  w, nullptr, {x}, y, nullptr, unsigned(m), map},
              t, m, k);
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
          RowGemm<1, MappedProjection<WeightFormat<Type::kQ4_K>, PackedRows>>));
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
                    Input format, hipStream_t stream) {
  const bool plain =
      type == Type::kF32 || type == Type::kF16 || type == Type::kBF16;
  const auto block = plain ? 1u : QuantBlockQK(type);
  if (!block || k % block || !w || !x || !out || (second && !other) ||
      (!map.ids && !map.offsets && map.experts != 1))
    return false;
  return moe::Dispatch(map, m, k, [&](const Rows& map) {
    const dim3 grid(map.entries, 1 + (m - 1) / 8);
    if (plain) {
      if (format != Input::kF32)
        return false;
      auto launch = [&](auto weight) {
        RowGemm<1><<<grid, 256, 0, stream>>>(
            MappedProjection<decltype(weight), moe::FloatInputs>{
                w,
                other,
                {static_cast<const float*>(x)},
                out,
                second,
                m,
                map,
                weight},
            map.entries, m, k);
      };
      if (type == Type::kF32)
        launch(moe::ScalarWeight<float>{});
      else if (type == Type::kF16)
        launch(moe::ScalarWeight<__half>{});
      else
        launch(moe::ScalarWeight<hip_bfloat16>{});
      return hipGetLastError() == hipSuccess;
    }
    switch (format) {
      case Input::kTiledQ8:
        return Tiled(type, w, other, x, out, second, m, k, map, stream);
      case Input::kF32:
        if (!VisitFormat(type, [&]<Type Format>() {
              RowGemm<1><<<grid, 256, 0, stream>>>(
                  MappedProjection<WeightFormat<Format>, DirectRows<float>>{
                      w,
                      other,
                      {static_cast<const float*>(x)},
                      out,
                      second,
                      m,
                      map},
                  map.entries, m, k);
            }))
          return false;
        break;
      case Input::kPackedQ8:
        if (map.ldx % 32)
          return false;
        if (!VisitFormat(type, [&]<Type Format>() {
              RowGemm<1><<<grid, 256, 0, stream>>>(
                  MappedProjection<WeightFormat<Format>, PackedRows>{
                      w,
                      other,
                      {static_cast<const w8a8::Q8_1Block*>(x)},
                      out,
                      second,
                      m,
                      map},
                  map.entries, m, k);
            }))
          return false;
        break;
      default:
        return false;
    }
    return hipGetLastError() == hipSuccess;
  });
}
}  // namespace gufo::hip::ggml
