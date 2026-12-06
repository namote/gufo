#pragma once
#include <type_traits>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/w8a8/split_gemm.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::w8a8 {
// Both activation layouts stage two sets of 16 signed bytes per token in
// fragment order. Separate scales omit the 64-byte side of an inline tile.
template<bool SeparateScales>
struct TileInput {
  const void* data;
  const float* scales;
  std::size_t blocks;
  static constexpr bool kHalfScales = false;
  __device__ int planes() const { return 1; }
  __device__ Words Codes(int, unsigned t, unsigned b, int,
                         unsigned half) const {
    const auto tile = (t / 16) * blocks + b;
    const auto* base =
        static_cast<const std::int8_t*>(data) +
        tile * (SeparateScales ? kQ8ActScaleOffset : kQ8ActTileBytes);
    return reinterpret_cast<const Words*>(base)[half * 16 + t % 16];
  }
  __device__ float Scale(int, unsigned t, unsigned b, int, unsigned) const {
    const auto tile = (t / 16) * blocks + b;
    if constexpr (SeparateScales)
      return scales[tile * 16 + t % 16];
    const auto* base =
        static_cast<const std::int8_t*>(data) + tile * kQ8ActTileBytes;
    return reinterpret_cast<const float*>(base + kQ8ActScaleOffset)[t % 16];
  }
};

template<class Output>
struct Projection {
  const void* weights;
  Output* out;
  unsigned stride, rows;
  float scale = 1.0F;
  static constexpr int input = 0;
  __device__ void Store(unsigned token, unsigned row, float value) const {
    if constexpr (std::is_same_v<Output, __half>) {
      const float scaled = value * scale;
      value = activation::SiluF(scaled);
    }
    out[std::size_t{token} * stride + row] = static_cast<Output>(value);
  }
  __device__ Projection Slice(unsigned tile, std::size_t blocks) const {
    const unsigned first = tile * 16;
    return {static_cast<const std::uint8_t*>(weights) +
                std::size_t{first} * blocks * 34,
            out + first, stride, min(16U, rows - first), scale};
  }
};
}  // namespace gufo::hip::w8a8
