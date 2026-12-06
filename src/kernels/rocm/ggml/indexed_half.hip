#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/ggml/indexed_half.hpp"
#include "src/kernels/rocm/w8a8/indexed_half.hpp"

namespace gufo::hip::ggml {
namespace {
struct Items {
  const void* weights;
  const _Float16* input;
  const int* input_index;
  std::size_t expert_stride;
  HalfTiles map;
  __device__ unsigned Size() const { return map.count; }
  __device__ w8a8::HalfItem operator()(unsigned i) const {
    const unsigned tile = map.tiles[i];
    const int expert = tile & 0xffff;
    const unsigned first = map.bounds[expert] + (tile >> 16) * map.height;
    const unsigned end = map.bounds[expert + 1];
    return {expert, int(first),
            first < end ? min(map.height, end - first) : 0u};
  }
};

template<core::GgmlType Type>
struct Weights {
  const void* first;
  const void* second;
  __device__ w8a8::HalfFragment operator()(const void* base, unsigned,
                                           unsigned col, unsigned k, unsigned b,
                                           unsigned h, unsigned product) const {
    const auto* bank = static_cast<const std::uint8_t*>(base);
    if (product)
      bank = static_cast<const std::uint8_t*>(second) +
             (bank - static_cast<const std::uint8_t*>(first));
    if constexpr (Type == core::GgmlType::kQ8_0)
      return w8a8::IndexedQ8Weights{}(bank, 0, col, k, b, h, 0);
    QuantSub16 group;
    DecodeQuantSub16(Type, bank + col * QuantRowBytes(Type, k), b * 2 + h,
                     group);
    w8a8::HalfFragment values;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j)
      values[j] = _Float16(group.scale * group.q[j] - group.offset);
    return values;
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
      value = first / (1.f + __expf(-first)) * up;
    else if (gate)
      value *= gate[i] / (1.f + __expf(-gate[i]));
    half[i] = __float2half(value);
  }
};
}  // namespace

hipError_t PrepareHalfTiles() {
  hipFuncAttributes attr{};
  const auto kernel = w8a8::IndexedQ8HalfGemm<8, 1, Items, Output<1>,
                                              Weights<core::GgmlType::kQ4_K>>;
  return hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(kernel));
}

bool ProjectHalfTiles(core::GgmlType type, const void* weights, const void* up,
                      const __half* input, HalfTiles tiles, const float* gate,
                      float* out, __half* half, unsigned channels, unsigned k,
                      hipStream_t stream) {
  const auto qk = QuantBlockQK(type);
  if (!weights || !input || !tiles.count || !tiles.height || !tiles.tiles ||
      !tiles.bounds || !tiles.gather || !tiles.scatter || !channels || !k ||
      !qk || k % qk || (out == nullptr) == (half == nullptr) ||
      ((up || gate) && !half) || (up && gate))
    return false;
  const Items items{weights, reinterpret_cast<const _Float16*>(input),
                    tiles.gather, channels * QuantRowBytes(type, k), tiles};
  const auto launch = [&]<core::GgmlType T, int Products, unsigned Groups,
                          unsigned TokenTiles>() {
    const dim3 grid((channels + Groups * 32 - 1) / (Groups * 32), tiles.count);
    w8a8::IndexedQ8HalfGemm<Groups, TokenTiles><<<grid, 256, 0, stream>>>(
        items, Output<Products>{tiles.scatter, channels, gate, out, half},
        channels, k, Weights<T>{weights, up});
  };
  const auto select = [&]<core::GgmlType T>() {
    if (up)
      launch.template operator()<T, 2, 2, 2>();
    else if (tiles.height <= 16)
      launch.template operator()<T, 1, 8, 1>();
    else if (tiles.height <= 64)
      launch.template operator()<T, 1, 4, 2>();
    else
      launch.template operator()<T, 1, 2, 2>();
  };
  using enum core::GgmlType;
  switch (type) {
    case kQ4_K:
      select.template operator()<kQ4_K>();
      break;
    case kQ5_K:
      select.template operator()<kQ5_K>();
      break;
    case kQ5_1:
      select.template operator()<kQ5_1>();
      break;
    case kQ8_0:
      select.template operator()<kQ8_0>();
      break;
    default:
      return false;
  }
  return hipGetLastError() == hipSuccess;
}
}  // namespace gufo::hip::ggml
