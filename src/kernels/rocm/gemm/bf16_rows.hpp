#pragma once
#include <limits>

#include "src/kernels/rocm/gemm/row_dot.hpp"

namespace gufo::hip::gemm {
template<unsigned Capacity>
struct Bf16Groups {
  LinearRows<hip_bfloat16, hip_bfloat16> matrices[Capacity];
  unsigned count;
  template<unsigned Tokens>
  __device__ void Project(unsigned row, unsigned first, unsigned tokens,
                          unsigned k) const {
    for (unsigned i = 0; i < count; ++i) {
      const auto& m = matrices[i];
      if (row < m.ldy) {
        m.template Project<Tokens>(row, first, tokens, k);
        return;
      }
      row -= m.ldy;
    }
  }
};
template<unsigned Capacity, class Group>
bool ProjectBf16Groups(const Group* groups, unsigned count, const void* x,
                       size_t tokens, size_t columns, hipStream_t stream) {
  if (!groups || !count || count > Capacity || !x || !tokens || !columns ||
      columns > UINT32_MAX || tokens > UINT32_MAX)
    return false;
  Bf16Groups<Capacity> map{};
  map.count = count;
  size_t rows = 0;
  for (unsigned i = 0; i < count; ++i) {
    const auto& g = groups[i];
    if (!g.weights_bfloat16 || !g.output || !g.rows ||
        g.rows > UINT32_MAX - rows)
      return false;
    map.matrices[i] = {static_cast<const hip_bfloat16*>(g.weights_bfloat16),
                       static_cast<const hip_bfloat16*>(x), g.output, columns,
                       g.rows};
    rows += g.rows;
  }
  LaunchRowMap(map, tokens, rows, columns, stream);
  return true;
}
}  // namespace gufo::hip::gemm
