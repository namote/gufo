#include <stdexcept>
#include <string>
#include <type_traits>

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
  unsigned scales, upper;
  float delta;
  std::uint32_t low[kBlocks / 2][4];
  std::uint32_t high[Type == core::GgmlType::kQ5_K ? 4 : 1];

  __device__ static KQuantGroup Fetch(const void* row, unsigned group,
                                      unsigned half) {
    const auto& b = static_cast<const Block*>(row)[group];
    KQuantGroup raw{};
    uint4 header;
    __builtin_memcpy(&header, &b, sizeof(header));
    raw.scales = half ? header.z : header.y;
    raw.upper = header.w >> (half * 4);
    raw.delta = __half2float(__ushort_as_half(header.x >> (half * 16)));
#pragma unroll
    for (unsigned i = 0; i < kBlocks / 2; ++i)
      LoadQuantWords16(b.qs + i * 32 + half * 16, raw.low[i]);
    if constexpr (Type == core::GgmlType::kQ5_K)
      LoadQuantWords16(b.qh + half * 16, raw.high);
    return raw;
  }

  __device__ QuantSub16 Decode(unsigned block, unsigned half) const {
    const unsigned shift = (block & 3) * 8;
    const float own =
        delta * KScale((scales >> shift) & 255, upper >> shift, block);
    const float peer = __builtin_bit_cast(
        float, XorLane(__builtin_bit_cast(unsigned, own), 16));
    QuantSub16 out;
    out.scale = half ? peer : own;
    out.offset = half ? own : peer;
    DecodeAffineCodes<Type == core::GgmlType::kQ5_K>(block, low[block / 2],
                                                     high, out);
    return out;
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
    if constexpr (Type == core::GgmlType::kQ8_0) {
      return Q8HalfStrip<16>::Fetch(static_cast<const Q8_0Block*>(row)[b],
                                    h * 16);
    } else if constexpr (Type == core::GgmlType::kQ5_1) {
      const auto& block = static_cast<const quant::block_q5_1*>(row)[b];
      std::uint64_t header;
      __builtin_memcpy(&header, &block, sizeof(header));
      asm("" : "+v"(header));
      quant::block_q5_1 raw;
      __builtin_memcpy(&raw, &header, sizeof(header));
      __builtin_memcpy(raw.low, block.low, sizeof(raw.low));
      return raw;
    } else {
      return KQuantGroup<Type>::Fetch(row, b, h);
    }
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
        group = raw.Decode(block, h);
      return DecodeHalfAffine(group);
    }
  }
};

template<int Products, bool HalfDown = false>
struct Output {
  static constexpr int kProducts = Products;
  static constexpr bool kHalfDown = HalfDown;
  const int* dest;
  unsigned stride;
  const float* gate;
  float* out;
  __half* half;
  template<class Value, class Staged>
  __device__ void StoreChunk(int row, unsigned col, const unsigned char* src,
                             unsigned valid) const {
    constexpr unsigned width = sizeof(uint4) / sizeof(Value);
    const auto i = std::size_t(row) * stride + col;
    Value values[width];
    src = static_cast<const unsigned char*>(__builtin_assume_aligned(src, 16));
    if constexpr (std::is_same_v<Value, Staged>) {
      __builtin_memcpy(values, src, sizeof(values));
    } else {
      Staged sums[width], gates[width]{};
      __builtin_memcpy(sums, src, sizeof(sums));
      if (valid == width) {
        using GatePack = Staged __attribute__((ext_vector_type(width)));
        GatePack packed;
        __builtin_memcpy(&packed, gate + i, sizeof(packed));
        // Keep the full vector load separate from scalar tail loads.
        asm("" : "+v"(packed));
        __builtin_memcpy(gates, &packed, sizeof(gates));
      } else {
#pragma unroll
        for (unsigned j = 0; j < width - 1; ++j)
          if (j < valid)
            gates[j] = gate[i + j];
      }
#pragma unroll
      for (unsigned j = 0; j < width; ++j)
        values[j] =
            Value(sums[j] * activation::GatedValue<true>(gates[j], gates[j]));
    }
    auto* dst = reinterpret_cast<unsigned char*>(
        std::is_same_v<Value, float> ? static_cast<void*>(out + i)
                                     : static_cast<void*>(half + i));
    if (valid == width) {
      using Words = std::uint32_t __attribute__((ext_vector_type(4)));
      auto packed = __builtin_bit_cast(Words, values);
      if constexpr (!std::is_same_v<Value, Staged>)
        asm("" : "+v"(packed));
      __builtin_memcpy(dst, &packed, sizeof(packed));
    } else {
#pragma unroll
      for (unsigned j = 0; j < width - 1; ++j)
        if (j < valid)
          __builtin_memcpy(dst + j * sizeof(Value), values + j, sizeof(Value));
    }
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
  const auto launch = [&]<int Products, bool HalfDown, unsigned Rows>() {
    constexpr unsigned columns = 128 / Products;
    const dim3 grid((channels + columns - 1) / columns, tiles.count);
    RoutedF16Product<Rows><<<grid, 256, 0, stream>>>(
        items,
        Output<Products, HalfDown>{tiles.scatter, channels, gate, out, half},
        channels, k, Weights<T>{weights, up});
  };
  const auto launch_height = [&]<int Products, bool HalfDown = false>() {
    if (tiles.height <= 16)
      launch.template operator()<Products, HalfDown, 16>();
    else if (tiles.height <= 64)
      launch.template operator()<Products, HalfDown, 64>();
    else
      launch.template operator()<Products, HalfDown, 128>();
  };
  if (up)
    launch_height.template operator()<2>();
  else if (half && !gate)
    launch_height.template operator()<1, true>();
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
