#include <limits>
#include <type_traits>

#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/ggml/dispatch.hpp"
#include "src/kernels/rocm/ggml/grouped.hpp"
#include "src/kernels/rocm/ggml/projection.hpp"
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

struct Pair {
  unsigned input, output;
  int expert;
};

__device__ unsigned InputCount(const Rows& map) {
  return map.source_rows ? map.source_rows
                         : 1 + (map.pairs - 1) / map.input_divisor;
}
__device__ bool ValidBounds(const Rows& map) {
  return map.offsets[0] == 0 &&
         unsigned(map.offsets[map.experts]) <= map.entries;
}

__device__ Pair Locate(const Rows& map, unsigned i) {
  int expert = 0;
  if (map.offsets) {
    if (!ValidBounds(map) || i >= unsigned(map.offsets[map.experts]))
      return {0, i, -1};
    unsigned lo = 0, hi = map.experts;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      if (unsigned(map.offsets[mid + 1]) <= i)
        lo = mid + 1;
      else
        hi = mid;
    }
    expert = int(lo);
  } else if (map.ids) {
    expert = map.ids[std::size_t(i / map.used) * map.ids_stride + i % map.used];
  }
  const unsigned dst = map.destination ? unsigned(map.destination[i]) : i;
  return {map.source ? unsigned(map.source[i]) : dst / map.input_divisor, dst,
          expert};
}

struct PackedRows {
  const w8a8::Q8_1Block* x;
  template<class Format>
  __device__ float Dot(Format type, const void* w, std::size_t row, unsigned k,
                       unsigned token, std::size_t ldx) const {
    const auto lane = threadIdx.x % 32;
    const std::size_t stride = ldx / 32;
    if (type == Type::kQ8_0) {
      float sums[1];
      w8a8::PackedRowDot(static_cast<const Q8_0Block*>(w) + row * (k / 32),
                         w8a8::PackedInput{x, stride}, token, 1, k / 32, sums);
      return sums[0];
    }
    const auto* weights =
        static_cast<const uint8_t*>(w) + row * QuantRowBytes(type, k);
    const auto* input = x + std::size_t(token) * stride;
    float result = 0;
    for (unsigned j = lane; j < k / 16; j += 32) {
      QuantSub16 weight;
      DecodeQuantSub16(type, weights, j, weight);
      const auto& block = input[j / 2];
      Words v;
      __builtin_memcpy(&v, block.qs + (j % 2) * 16, sizeof(v));
      int dot = 0;
#pragma unroll
      for (int n = 0; n < 4; ++n)
        dot =
            __builtin_amdgcn_sudot4(true, weight.w[n], true, v[n], dot, false);
      result += (weight.scale * __low2float(block.ds)) * dot;
      // Affine GGML formats share their minimum across both K16 halves.
      // Q8_1 records the scale-weighted sum of the entire K32 in ds.y.
      if (j % 2 == 0 && weight.offset != 0)
        result -= weight.offset * __high2float(block.ds);
    }
    for (int d = 16; d; d /= 2)
      result += XorLane(result, d);
    return result;
  }
};

template<class X>
struct DirectRows {
  const X* x;
  template<class Format>
  __device__ float Dot(Format type, const void* w, std::size_t row, unsigned k,
                       unsigned token, std::size_t ldx) const {
    return QuantWarpBlockDot(type, w, row, x + std::size_t(token) * ldx, k,
                             threadIdx.x % 32, 0, 1);
  }
};

__device__ float FiniteOrZero(float value) {
  return (__float_as_uint(value) & 0x7f800000U) == 0x7f800000U ? 0.F : value;
}

template<Type Format, class InputRows>
__global__ __launch_bounds__(256) void MappedRows(const void* w,
                                                  const void* other,
                                                  InputRows input, float* y,
                                                  float* second, unsigned m,
                                                  unsigned k, Rows map) {
  const auto r = blockIdx.y * 8 + threadIdx.x / 32;
  if (r >= m)
    return;
  const auto pair = Locate(map, blockIdx.x);
  if (pair.output >= map.pairs || pair.input >= InputCount(map))
    return;
  const bool valid = unsigned(pair.expert) < map.experts;
  if (!valid && (map.offsets || !map.zero_invalid))
    return;
  float first = 0, next = 0;
  if (valid) {
    const auto row = std::size_t(pair.expert) * m + r;
    first = input.Dot(WeightFormat<Format>{}, w, row, k, pair.input, map.ldx);
    if (other)
      next =
          input.Dot(WeightFormat<Format>{}, other, row, k, pair.input, map.ldx);
    if (map.scale) {
      first *= map.scale[pair.expert];
      next *= map.scale[pair.expert];
    }
  }
  if (threadIdx.x % 32 == 0) {
    if (map.zero_invalid) {
      first = FiniteOrZero(first);
      next = FiniteOrZero(next);
    }
    const auto off = std::size_t(pair.output) * map.ldy + r;
    y[off] = other && !second ? (first / (1.F + __expf(-first))) * next : first;
    if (second)
      second[off] = next;
  }
}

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
          MappedRows<Format><<<dim3(t, 1 + (m - 1) / 8), 256, 0, stream>>>(
              w, nullptr, DirectRows<X>{x}, y, nullptr, m, k, map);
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
      reinterpret_cast<const void*>(MappedRows<Type::kQ4_K, PackedRows>));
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
  const auto block = QuantBlockQK(type);
  if (!m || !k || !block || k % block || !w || !x || !out ||
      (second && !other) || !map.pairs || !map.experts || !map.used ||
      !map.input_divisor || (map.ids && map.ids_stride < map.used) ||
      (!map.ids && !map.offsets && map.experts != 1))
    return false;
  if (!map.ldx)
    map.ldx = k;
  if (!map.ldy)
    map.ldy = m;
  if (map.ldx < k || (map.pairs > 1 && map.ldy < m))
    return false;
  if (!map.entries)
    map.entries = map.pairs;
  if (!map.offsets && map.entries != map.pairs)
    return false;
  const dim3 grid(map.entries, 1 + (m - 1) / 8);
  switch (format) {
    case Input::kTiledQ8:
      return Tiled(type, w, other, x, out, second, m, k, map, stream);
    case Input::kF32:
      if (!VisitFormat(type, [&]<Type Format>() {
            MappedRows<Format><<<grid, 256, 0, stream>>>(
                w, other, DirectRows<float>{static_cast<const float*>(x)}, out,
                second, m, k, map);
          }))
        return false;
      break;
    case Input::kPackedQ8:
      if (map.ldx % 32)
        return false;
      if (!VisitFormat(type, [&]<Type Format>() {
            MappedRows<Format><<<grid, 256, 0, stream>>>(
                w, other, PackedRows{static_cast<const w8a8::Q8_1Block*>(x)},
                out, second, m, k, map);
          }))
        return false;
      break;
    default:
      return false;
  }
  return hipGetLastError() == hipSuccess;
}
}  // namespace gufo::hip::ggml
