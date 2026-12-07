#include <stdexcept>
#include <string>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/half.hpp"
#include "src/kernels/rocm/moe/half_product.hpp"

namespace gufo::hip::moe {
namespace {
struct Items {
  const void* weights;
  const _Float16* input;
  const int* input_index;
  std::size_t expert_stride;
  HalfTiles map;
  __device__ unsigned Size() const {
    return map.bucket_count ? *map.bucket_count : map.count;
  }
  __device__ HalfItem operator()(unsigned i) const {
    if (map.buckets) {
      const auto item = map.buckets[i];
      return {int(item.expert), int(item.first), item.count};
    }
    const unsigned tile = map.tiles[i];
    const int expert = tile & 0xffff;
    const unsigned first = map.bounds[expert] + (tile >> 16) * map.height;
    const unsigned end = map.bounds[expert + 1];
    return {expert, int(first),
            first < end ? min(map.height, end - first) : 0u};
  }
};

template<core::GgmlType Type>
struct KQuantGroup {
  static_assert(Type == core::GgmlType::kQ4_K || Type == core::GgmlType::kQ5_K);
  using Block =
      std::conditional_t<Type == core::GgmlType::kQ5_K, Q5KBlock, Q4KBlock>;
  static constexpr unsigned kBlocks = QuantBlockQK(Type) / 32;
  struct Header {
    __half d, dmin;
    decltype(Block::scales) scales;
  } header;
  static_assert(sizeof(Header) == sizeof(uint4));
  std::uint32_t low[kBlocks / 2][4];
  std::uint32_t high[Type == core::GgmlType::kQ5_K ? 4 : 1];

  __device__ static KQuantGroup Fetch(const void* row, unsigned group,
                                      unsigned half) {
    const auto& b = static_cast<const Block*>(row)[group];
    KQuantGroup raw{};
    __builtin_memcpy(&raw.header, &b, sizeof(raw.header));
#pragma unroll
    for (unsigned i = 0; i < kBlocks / 2; ++i)
      LoadQuantWords16(b.qs + i * 32 + half * 16, raw.low[i]);
    if constexpr (Type == core::GgmlType::kQ5_K)
      LoadQuantWords16(b.qh + half * 16, raw.high);
    return raw;
  }

  __device__ QuantSub16 Decode(unsigned block) const {
    const unsigned scale = block & 3;
    RawWeights<Type> r{};
    r.d = header.d;
    r.dmin = header.dmin;
    r.sc0 = header.scales[scale];
    r.sc1 = header.scales[scale + 4];
    r.sc2 = header.scales[scale + 8];
    r.sub = block * 2;
    __builtin_memcpy(r.low, low[block / 2], sizeof(r.low));
    if constexpr (Type == core::GgmlType::kQ5_K)
      __builtin_memcpy(r.high, high, sizeof(r.high));
    return DecodeRaw(r);
  }
};

template<core::GgmlType Type>
struct Weights {
  static constexpr unsigned kBlocks = QuantBlockQK(Type) / 32;
  const void* first;
  const void* second;
  __device__ const std::uint8_t* Row(const void* base, unsigned col, unsigned k,
                                     unsigned product) const {
    const auto* bank = static_cast<const std::uint8_t*>(base);
    if (product)
      bank = static_cast<const std::uint8_t*>(second) +
             (bank - static_cast<const std::uint8_t*>(first));
    return bank + col * QuantRowBytes(Type, k);
  }
  __device__ auto Fetch(const void* row, unsigned b, unsigned h) const {
    if constexpr (Type == core::GgmlType::kQ8_0)
      return Q8HalfStrip<16>::Fetch(static_cast<const Q8_0Block*>(row)[b],
                                    h * 16);
    else if constexpr (Type == core::GgmlType::kQ5_1)
      return static_cast<const quant::block_q5_1*>(row)[b];
    else
      return KQuantGroup<Type>::Fetch(row, b, h);
  }
  __device__ HalfFragment Decode(const auto& raw, unsigned block,
                                 unsigned h) const {
    if constexpr (Type == core::GgmlType::kQ8_0) {
      return raw.Decode();
    } else {
      QuantSub16 group{};
      if constexpr (Type == core::GgmlType::kQ5_1)
        DecodeFiveBitRow(raw, h, group);
      else
        group = raw.Decode(block);
      HalfFragment values;
#pragma unroll
      for (unsigned j = 0; j < 16; ++j)
        values[j] = _Float16(group.scale * group.q[j] - group.offset);
      return values;
    }
  }
};

template<int Products>
struct Output {
  static constexpr int kProducts = Products;
  const int* dest;
  unsigned stride;
  const float* gate;
  float* out;
  __half* half;
  __device__ void Store(int, unsigned pos, unsigned col, float first,
                        float up = 0) const {
    if (dest[pos] < 0)
      return;
    const auto i = std::size_t(dest[pos]) * stride + col;
    if (out) {
      out[i] = first;
      return;
    }
    float value = first;
    if constexpr (Products == 2)
      value = activation::GatedValue<true>(first, first) * up;
    else if (gate)
      value *= activation::GatedValue<true>(gate[i], gate[i]);
    half[i] = __float2half(value);
  }
};
template<core::GgmlType T>
bool ProjectHalfTiles(const void* weights, const void* up, const __half* input,
                      HalfTiles tiles, const float* gate, float* out,
                      __half* half, unsigned channels, unsigned k,
                      hipStream_t stream) {
  const auto qk = QuantBlockQK(T);
  if (!weights || !input || !tiles.count || !tiles.height ||
      (!tiles.tiles && !(tiles.buckets && tiles.bucket_count)) ||
      !tiles.bounds || !tiles.gather || !tiles.scatter || !channels || !k ||
      !qk || k % qk || (out == nullptr) == (half == nullptr) ||
      ((up || gate) && !half) || (up && gate))
    return false;
  const Items items{weights, reinterpret_cast<const _Float16*>(input),
                    tiles.gather, channels * QuantRowBytes(T, k), tiles};
  const auto launch = [&]<int Products, unsigned Rows>() {
    constexpr unsigned columns = 128 / Products;
    const dim3 grid((channels + columns - 1) / columns, tiles.count);
    RoutedF16Product<Rows><<<grid, 256, 0, stream>>>(
        items, Output<Products>{tiles.scatter, channels, gate, out, half},
        channels, k, Weights<T>{weights, up});
  };
  const auto launch_height = [&]<int Products>() {
    if (tiles.height <= 16)
      launch.template operator()<Products, 16>();
    else if (tiles.height <= 64)
      launch.template operator()<Products, 64>();
    else
      launch.template operator()<Products, 128>();
  };
  if (up)
    launch_height.template operator()<2>();
  else
    launch_height.template operator()<1>();
  return hipGetLastError() == hipSuccess;
}

template<core::GgmlType T>
bool HalfTileAligned(HalfTileShape shape) {
  static_assert(QuantBlockQK(T) != 0);
  return shape.channels && shape.columns &&
         shape.columns % QuantBlockQK(T) == 0;
}

using enum core::GgmlType;
// Keep gate/up and down eligibility independent so the planner can preserve
// the existing mix of fast and generic expert projections.
constexpr HalfTileRegistry::Entry kHalfTiles[] = {
    {{kHalfTileGateUp, kQ4_K, "whole_block"},
     HalfTileAligned<kQ4_K>,
     ProjectHalfTiles<kQ4_K>},
    {{kHalfTileGateUp, kQ5_K, "whole_block"},
     HalfTileAligned<kQ5_K>,
     ProjectHalfTiles<kQ5_K>},
    {{kHalfTileDown, kQ5_K, "whole_block"},
     HalfTileAligned<kQ5_K>,
     ProjectHalfTiles<kQ5_K>},
    {{kHalfTileDown, kQ5_1, "whole_block"},
     HalfTileAligned<kQ5_1>,
     ProjectHalfTiles<kQ5_1>},
    {{kHalfTileDown, kQ8_0, "whole_block"},
     HalfTileAligned<kQ8_0>,
     ProjectHalfTiles<kQ8_0>},
};

constexpr HalfTileRegistry kRegistry{kHalfTiles};

HalfTileKernel ResolveHalfTiles(core::GgmlType type, HalfTileShape shape) {
  if (const auto gate = kRegistry.Resolve(kHalfTileGateUp, type, shape))
    return gate;
  return kRegistry.Resolve(kHalfTileDown, type, shape);
}

}  // namespace

bool ProjectHalfTiles(core::GgmlType type, const void* weights, const void* up,
                      const __half* input, HalfTiles tiles, const float* gate,
                      float* out, __half* half, unsigned channels, unsigned k,
                      hipStream_t stream) {
  const auto project = ResolveHalfTiles(type, {channels, k});
  return project && project(weights, up, input, tiles, gate, out, half,
                            channels, k, stream);
}

hipError_t PrepareHalfTiles() {
  hipFuncAttributes attr{};
  const auto kernel =
      RoutedF16Product<16, Items, Output<1>, Weights<core::GgmlType::kQ4_K>>;
  return hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(kernel));
}

const HalfTileRegistry& SharedHalfTileRegistry() {
  return kRegistry;
}

namespace {

// Routed expert GEMMs: assignment rows are compacted by expert with every
// bucket padded to a 16-row tile (`pad_bounds`), so a token tile never
// straddles experts; `rows_out` maps a compact row to its (token, slot)
// output row or -1 for padding.
constexpr std::size_t kRoutedTileTokens = 16;

}  // namespace

std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts) {
  return slots + (n_experts * (kRoutedTileTokens - 1));
}

void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream) {
  const auto status =
      GroupCountedRows(ids, counts, cursors, rows_token, rows_slot, pad_bounds,
                       n_tokens, n_experts, k, kRoutedTileTokens, stream);
  if (status != hipSuccess)
    throw std::invalid_argument(hipGetErrorString(status));
}

bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* gate, float* out, __half* half, std::size_t m,
                   std::size_t k, hipStream_t stream) {
  return ProjectHalfTiles(
      static_cast<core::GgmlType>(type), w, nullptr, x,
      {tiles, pad_bounds, rows_in, rows_out, n_tiles, tile_rows}, gate, out,
      half, m, k, stream);
}

bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream) {
  return ProjectHalfTiles(static_cast<core::GgmlType>(type), gate, up, x,
                          {tiles, pad_bounds, rows_in, rows_out, n_tiles, 128},
                          nullptr, nullptr, out, m, k, stream);
}

}  // namespace gufo::hip::moe
