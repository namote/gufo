#pragma once

#include "src/core/quant/exl3/gemv.hpp"
#if defined(__HIPCC__)
#include "src/core/quant/exl3/trellis.hpp"
#endif

namespace gufo::hip::exl3 {
/// FP16 lane-major input slabs of the EXL3 decode projections that follow a
/// producer epilogue (gufo::hip::LaunchExl3FastProjections / LaunchExl3FastMlp
/// with input_rotated): consumer c's slab starts at out + c * 8 * k and holds
/// the producer's rows rotated with suh[c], M = pass_rows
/// (Exl3FastPassRows of the row count). count == 0: no slabs.
/// Nonzero `row_major` (one consumer): the EXL3 prefill layout instead, the
/// rotated rows [row][k] at `out`, the slab Exl3RotateRowsGrouped writes.
struct Exl3InputSlabs {
  const std::uint16_t* suh[gufo::hip::kExl3FastMaxGroup]{};
  std::uint16_t* out{nullptr};
  std::uint32_t count{0};
  std::uint32_t pass_rows{0};
  std::uint32_t k{0};
  std::uint32_t row_major{0};
};

#if defined(__HIPCC__)
/// Consumer c's FP16 slab and suh of `slabs` (c < slabs.count; wave-uniform
/// selection, no dynamic indexing of the argument block).
struct SlabTarget {
  const _Float16* suh;
  _Float16* out;
};
__device__ __forceinline__ SlabTarget SlabOf(const Exl3InputSlabs& slabs,
                                             unsigned c) {
  const std::uint16_t* suh = slabs.suh[0];
  if (c == 1)
    suh = slabs.suh[1];
  else if (c == 2)
    suh = slabs.suh[2];
  return {reinterpret_cast<const _Float16*>(suh),
          reinterpret_cast<_Float16*>(slabs.out) +
              std::size_t{c} * kMaxRows * slabs.k};
}

/// Rotates one 128-element segment (v[j] = element first + j, first =
/// segment * 128 + 4 * lane) of slab row `row` into every consumer's slab.
__device__ __forceinline__ void RotateIntoSlabs(const float (&v)[4],
                                                unsigned lane, unsigned first,
                                                unsigned row,
                                                const Exl3InputSlabs& slabs) {
  if (slabs.row_major) {
    float w[4] = {v[0], v[1], v[2], v[3]};
    RotateInputSegment(
        w, lane, first, reinterpret_cast<const _Float16*>(slabs.suh[0]),
        reinterpret_cast<_Float16*>(slabs.out) + std::size_t{row} * slabs.k,
        row, slabs.pass_rows, true);
    return;
  }
  for (unsigned c = 0; c < slabs.count; ++c) {
    const SlabTarget target = SlabOf(slabs, c);
    float w[4] = {v[0], v[1], v[2], v[3]};
    RotateInputSegment(w, lane, first, target.suh, target.out, row,
                       slabs.pass_rows);
  }
}

#endif
}  // namespace gufo::hip::exl3
