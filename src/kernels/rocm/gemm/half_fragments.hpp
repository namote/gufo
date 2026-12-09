#pragma once

#include <cstddef>

// Fragment-major FP16 rows: [ceil(rows/16)][k/16][2][16][8]. One 16-row x K16
// WMMA operand is 512 contiguous bytes, K0-7 of its 16 rows, then K8-15, so
// a prefill GEMM loads it with 256-byte coalesced reads and can hold it in
// registers. Rows past the last written row of the final fragment are never
// written; they only feed masked output tokens. k % 16 == 0. Row r of a
// block starting at a row that is a multiple of 16 begins at the same
// element offset as in the row-major form (r * k), so row offsets carry over.
namespace gufo::hip {
/// FP16 prefill activation rows: row-major [rows][k] or fragment-major.
enum class HalfLayout { kRowMajor, kFragments };
#if defined(__HIPCC__)
__host__ __device__
#endif
    constexpr std::size_t HalfFragmentOffset(std::size_t row, std::size_t col,
                                             std::size_t k) {
  return (row / 16) * 16 * k + (col / 16) * 256 + ((col / 8) % 2) * 128 +
         (row % 16) * 8 + col % 8;
}
/// Fragment-major rows need whole K16 operands.
constexpr bool HalfFragmentWidth(std::size_t k) {
  return k % 16 == 0;
}
/// Bytes of `rows` fragment-major FP16 rows of width k.
constexpr std::size_t HalfFragmentBytes(std::size_t rows, std::size_t k) {
  return (rows + 15) / 16 * 16 * k * 2;
}
}  // namespace gufo::hip
