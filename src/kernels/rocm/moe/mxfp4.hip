#include <hip/hip_fp16.h>

#include <algorithm>

#include "src/kernels/rocm/activation/squared_relu.hpp"
#include "src/kernels/rocm/moe/mxfp4.hpp"
#include "src/kernels/rocm/moe/mxfp4_decode.hpp"
#include "src/kernels/rocm/sync.hpp"

namespace gufo::hip::moe {
namespace {

constexpr unsigned kWaves = 8;
// HIP's grid y limit; further tiles stride.
constexpr unsigned kGridYLimit = 65535;

// One wave owns Rows output rows of one expert tile. Lane l reads the
// 8-value units l, l + 32, ... of each row (4 code bytes and the unit's
// scale byte; a wave's loads are 128 contiguous code bytes), decodes them
// once and dots them with every assignment of the tile (at most Tokens).
// The block's waves cover consecutive row groups of the same tile.
template<unsigned Tokens, unsigned Rows>
__global__ __launch_bounds__(kWaves * 32) void RoutedMxfp4TileKernel(
    const std::uint8_t* __restrict__ w, const float* __restrict__ x,
    std::size_t ldx, unsigned input_divisor, Mxfp4Tiles tiles,
    float* __restrict__ out, std::size_t ldy, unsigned channels, unsigned k,
    unsigned experts, float clamp) {
#pragma clang fp reassociate(off) contract(off)
  const unsigned lane = threadIdx.x % 32;
  const unsigned r0 = (blockIdx.x * kWaves + threadIdx.x / 32) * Rows;
  if (r0 >= channels)
    return;
  // Tiles past the grid's y extent (the launch limit) stride by gridDim.y.
  for (unsigned index = blockIdx.y, end = min(*tiles.count, tiles.capacity);
       index < end; index += gridDim.y) {
  const RouteTile tile = tiles.tiles[index];
  if (tile.expert >= experts)
    continue;
  const unsigned count = min(tile.count, Tokens);
  const unsigned live = min(Rows, channels - r0);
  const std::size_t row_bytes = quant::Mxfp4RowBytes(k);
  const std::uint8_t* rows =
      w + (std::size_t(tile.expert) * channels + r0) * row_bytes;
  const float* input[Tokens];
#pragma unroll
  for (unsigned t = 0; t < Tokens; ++t)
    input[t] = x + std::size_t(tile.slots[t < count ? t : 0] / input_divisor) *
                       ldx;
  // Row-relative scales: R multiplies the F32 sum, before the activation.
  float row_scale[Rows];
#pragma unroll
  for (unsigned r = 0; r < Rows; ++r)
    __builtin_memcpy(&row_scale[r],
                     __builtin_assume_aligned(
                         rows + min(r, live - 1) * row_bytes + k / 2 + k / 32,
                         4),
                     sizeof(float));
  float acc[Rows][Tokens]{};
  for (unsigned unit = lane; unit < k / 8; unit += 32) {
    std::uint32_t codes[Rows], scales[Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
      // A row past the matrix repeats the last live row; its sums are
      // never stored.
      const auto* row = rows + min(r, live - 1) * row_bytes;
      __builtin_memcpy(&codes[r], __builtin_assume_aligned(row + unit * 4, 4),
                       sizeof(codes[r]));
      scales[r] = row[k / 2 + unit / 4];
    }
    float xs[Tokens][8];
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t)
      if (t < count)
        __builtin_memcpy(xs[t],
                         __builtin_assume_aligned(input[t] + unit * 8, 16),
                         sizeof(xs[t]));
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
      std::uint32_t pairs[4];
      E2m1Halves(codes[r], pairs);
      float values[8];
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const auto pair = __builtin_bit_cast(__half2, pairs[j]);
        values[2 * j] = __low2float(pair);
        values[2 * j + 1] = __high2float(pair);
      }
      const float scale = E8m0Float(scales[r]);
#pragma unroll
      for (unsigned t = 0; t < Tokens; ++t) {
        if (t >= count)
          continue;
        float dot = 0.F;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j)
          dot = __builtin_fmaf(values[j], xs[t][j], dot);
        acc[r][t] = __builtin_fmaf(dot, scale, acc[r][t]);
      }
    }
  }
#pragma unroll
  for (unsigned r = 0; r < Rows; ++r)
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
      if (t >= count)
        continue;
      const float sum = WaveSum(acc[r][t]) * row_scale[r];
      if (lane == 0 && r < live)
        out[std::size_t(tile.slots[t]) * ldy + r0 + r] =
            clamp > 0.F ? activation::ClampedSquaredRelu(sum, clamp) : sum;
    }
  }
}

}  // namespace

bool RoutedMxfp4Tiles(const void* w, const float* x, std::size_t ldx,
                      unsigned input_divisor, Mxfp4Tiles tiles, float* out,
                      std::size_t ldy, unsigned channels, unsigned k,
                      unsigned experts, float clamp, hipStream_t stream) {
  if (!w || !x || !out || !tiles.tiles || !tiles.count || !channels ||
      !experts || !input_divisor || !Mxfp4RowShape(k) || ldx < k ||
      ldx % 4 || reinterpret_cast<std::uintptr_t>(x) % 16 || ldy < channels ||
      !tiles.tile_rows || tiles.tile_rows > 8 || !(clamp >= 0.F))
    return false;
  if (!tiles.capacity)
    return true;
  // Wider K keeps each lane busy with more units of fewer rows.
  const auto launch = [&]<unsigned Tokens>() {
    const auto run = [&]<unsigned Rows>() {
      const dim3 grid((channels + kWaves * Rows - 1) / (kWaves * Rows),
                      std::min(tiles.capacity, kGridYLimit));
      RoutedMxfp4TileKernel<Tokens, Rows><<<grid, kWaves * 32, 0, stream>>>(
          static_cast<const std::uint8_t*>(w), x, ldx, input_divisor, tiles,
          out, ldy, channels, k, experts, clamp);
    };
    if (k <= 1024)
      run.template operator()<4>();
    else
      run.template operator()<2>();
  };
  if (tiles.tile_rows == 1)
    launch.template operator()<1>();
  else if (tiles.tile_rows == 2)
    launch.template operator()<2>();
  else if (tiles.tile_rows <= 4)
    launch.template operator()<4>();
  else
    launch.template operator()<8>();
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::hip::moe
