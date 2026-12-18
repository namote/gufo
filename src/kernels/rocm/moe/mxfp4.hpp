#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/quant/mxfp4.hpp"
#include "src/kernels/rocm/moe/group_types.hpp"
#include "src/kernels/rocm/moe/shape.hpp"

// Routed MXFP4 experts (resident rows: core/quant/mxfp4.hpp). The device
// decoders are in mxfp4_decode.hpp.
namespace gufo::hip::moe {

/// Expert tiles of a routed launch: `count` (device) tiles of at most
/// `tile_rows` assignments (RouteTile, BuildRouteTiles or RouterTopKTiles),
/// `capacity` the most the grid covers (the assignment count bounds it).
struct Mxfp4Tiles {
  const RouteTile* tiles;
  const std::uint32_t* count;
  unsigned capacity, tile_rows;
};

/// Routed MXFP4 projection over expert tiles, for decode and verify rows:
/// for each tile assignment a (token * used + slot),
///   out[a * ldy + r] = f(sum_i W_e[r][i] * x[(a / input_divisor) * ldx + i])
/// with W_e expert e's `channels` x `k` resident rows (`w` stacks `experts`
/// of them) and f = ClampedSquaredRelu(., squared_relu_clamp) when the
/// clamp is positive, else identity. A wave decodes each weight row once
/// for every assignment of its tile. Returns false without launching unless
/// Mxfp4RowShape(k), tile_rows in 1..8, ldx >= k with ldx % 4 == 0, x
/// 16-byte aligned, ldy >= channels and the clamp is not negative.
bool RoutedMxfp4Tiles(const void* w, const float* x, std::size_t ldx,
                      unsigned input_divisor, Mxfp4Tiles tiles, float* out,
                      std::size_t ldy, unsigned channels, unsigned k,
                      unsigned experts, float squared_relu_clamp,
                      hipStream_t stream);

}  // namespace gufo::hip::moe
