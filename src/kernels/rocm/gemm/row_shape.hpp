#pragma once

namespace gufo::hip::gemm {

// Keep two K halves for narrow, aligned F16 projections at every token width.
constexpr bool SplitF16RowShape(unsigned rows, unsigned k) {
  return rows && rows <= k / 32 && k % (2 * 32 * 8) == 0;
}

}  // namespace gufo::hip::gemm
