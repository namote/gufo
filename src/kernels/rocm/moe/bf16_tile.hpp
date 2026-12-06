#pragma once
#include <stdexcept>

#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/moe/activation.hpp"
#include "src/kernels/rocm/moe/bf16_planes.hpp"
#include "src/kernels/rocm/moe/dispatch.hpp"
#include "src/kernels/rocm/moe/mx_weight.hpp"

namespace gufo::hip::moe {
struct Bf16ExpertTile {
  const void* weights;
  const uint8_t* exponent;
  const float* scale;
  const uint16_t* planes;
  size_t plane_stride;
  const int *source, *count, *experts, *start, *size;
  float* out;
  uint16_t* activation;
  size_t activation_stride;
  const int* destination;
  const float* route_weight;
  unsigned rows, k;
  float beta{}, linear_beta{};
};
template<bool Gate, bool Mx, int Terms>
struct PlaneProduct : Bf16ExpertTile {
  static constexpr bool kGrouped = true;
  Rows map;
  unsigned tokens{}, first_row{}, first{}, expert{};
  mutable gemm::Fragment gate{};
  __device__ PlaneProduct Get(unsigned index, unsigned height) const {
    auto tile = *this;
    const auto item = blockIdx.y;
    if (item < unsigned(*count)) {
      tile.first = start[item];
      tile.tokens = size[item];
      tile.expert = experts[item];
      if (tile.expert >= map.experts || tile.first >= map.pairs ||
          tile.tokens > map.pairs - tile.first)
        tile.tokens = 0;
      tile.first_row = index * height;
    }
    return tile;
  }
  __device__ unsigned Channel(unsigned r) const {
    if constexpr (Gate)
      return (r / 32) * 16 + r % 16 + (r / 16 % 2) * (rows / 2);
    return r;
  }
  __device__ unsigned WeightBits(size_t offset) const {
    if constexpr (Mx)
      return MxWeight{exponent}.Bits(weights, offset);
    return static_cast<const uint16_t*>(weights)[offset];
  }
  __device__ size_t Offset(unsigned row, unsigned c) const {
    return (size_t(expert) * rows + Channel(row)) * k + c;
  }
  __device__ float Weight(unsigned r, unsigned c) const {
    return __uint_as_float(WeightBits(Offset(r, c)) << 16);
  }
  __device__ uint4 Weight8(unsigned r, unsigned c) const {
    const auto offset = Offset(r, c);
    uint4 bits;
    if constexpr (Mx) {
      uint16_t b[8];
      for (unsigned i = 0; i < 8; ++i)
        b[i] = WeightBits(offset + i);
      bits = __builtin_bit_cast(uint4, b);
    } else
      __builtin_memcpy(&bits, static_cast<const uint16_t*>(weights) + offset,
                       sizeof(bits));
    return bits;
  }
  __device__ const uint16_t* Input(unsigned term, unsigned t,
                                   unsigned c) const {
    const unsigned pos = first + t;
    return planes + term * plane_stride +
           size_t(source ? unsigned(source[pos]) : pos) * k + c;
  }
  __device__ float Activation(unsigned term, unsigned t, unsigned c) const {
    return __uint_as_float(unsigned(*Input(term, t, c)) << 16);
  }
  __device__ uint4 Activation8(unsigned term, unsigned t, unsigned c) const {
    uint4 bits;
    __builtin_memcpy(&bits, Input(term, t, c), sizeof(bits));
    return bits;
  }
  __device__ void Store(gemm::Fragment v, unsigned t, unsigned r) const {
    if constexpr (Gate)
      if ((r / 16) % 2 == 0) {
        gate = v;
        return;
      }
    const unsigned col = Channel(r + threadIdx.x % 16);
    if (col >= rows)
      return;
    const float sc = scale ? scale[expert] : 1.f;
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned tok = t + 2 * i + threadIdx.x % 32 / 16;
      if (tok >= tokens)
        continue;
      const unsigned pos = first + tok;
      if constexpr (Gate) {
        const auto ff = rows / 2, channel = col - ff;
        if (channel >= ff)
          continue;
        const float g = gate[i] * sc, u = v[i] * sc;
        uint32_t terms[Terms];
        split_terms<Terms>(Situ(g, u, beta, linear_beta), terms);
        for (unsigned j = 0; j < Terms; ++j)
          activation[j * activation_stride + size_t(pos) * ff + channel] =
              terms[j];
      } else
        out[size_t(destination[pos]) * rows + col] =
            v[i] * (sc * route_weight[pos]);
    }
  }
};
template<bool Gate>
void ProjectBf16Tiles(hipStream_t stream, Bf16ExpertTile a, Rows rows,
                      unsigned jobs, int tile, int terms) {
  if (!jobs || !rows.pairs)
    return;
  if ((tile != 32 && tile != 128) || (Gate && a.rows % 32) || terms < 1 ||
      terms > 3 || (a.exponent && a.k % 32))
    throw std::invalid_argument("invalid grouped BF16 tile");
  if constexpr (!Gate)
    rows.input_divisor = 1;
  if (!Dispatch(rows, a.rows, a.k, [&](const Rows& map) {
        const dim3 grid((a.rows + 127) / 128, jobs);
        auto launch = [&]<int N, int T, bool Mx>() {
          gemm::TiledGemm<true, 128, N, 4, 2, T><<<grid, 256, 0, stream>>>(
              PlaneProduct<Gate, Mx, T>{a, map}, a.k);
        };
        auto width = [&]<int T, bool Mx>() {
          if (tile == 32)
            launch.template operator()<32, T, Mx>();
          else
            launch.template operator()<128, T, Mx>();
        };
        auto planes = [&]<bool Mx>() {
          if (terms == 1)
            width.template operator()<1, Mx>();
          else if (terms == 2)
            width.template operator()<2, Mx>();
          else
            width.template operator()<3, Mx>();
        };
        if (a.exponent)
          planes.template operator()<true>();
        else
          planes.template operator()<false>();
        return true;
      }))
    throw std::invalid_argument("invalid grouped BF16 matrix shape");
}
}  // namespace gufo::hip::moe
