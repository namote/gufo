#pragma once
#include <type_traits>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/w8a8/split_gemm.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::w8a8 {
struct TileInput {
  const void* data;
  std::size_t blocks;
  static constexpr bool kHalfScales = false;
  __device__ int planes() const { return 1; }
  __device__ Words Codes(int, unsigned t, unsigned b, int,
                         unsigned half) const {
    const auto* base = Q8ActTile(data, blocks, t / 16, b);
    return reinterpret_cast<const Words*>(base)[half * 16 + t % 16];
  }
  __device__ float Scale(int, unsigned t, unsigned b, int, unsigned) const {
    const auto* base = Q8ActTile(data, blocks, t / 16, b);
    return reinterpret_cast<const float*>(base + kQ8ActScaleOffset)[t % 16];
  }
};

template<class Output>
struct Projection {
  const void* weights;
  Output* out;
  unsigned stride, rows;
  std::size_t blocks;
  float scale = 1.0F;
  static constexpr int input = 0;
  __device__ void Store(unsigned token, unsigned row, float value) const {
    if constexpr (std::is_same_v<Output, __half>) {
      const float scaled = value * scale;
      value = activation::SiluF(scaled);
    }
    out[std::size_t{token} * stride + row] = static_cast<Output>(value);
  }
  __device__ Projection operator()(unsigned tile) const {
    const unsigned first = tile * 16;
    return {static_cast<const std::uint8_t*>(weights) +
                std::size_t{first} * blocks * 34,
            out + first,
            stride,
            min(16U, rows - first),
            blocks,
            scale};
  }
};
}  // namespace gufo::hip::w8a8
