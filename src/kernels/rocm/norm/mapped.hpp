#pragma once

#include "src/kernels/rocm/norm/rows.hpp"

namespace gufo::hip::norm {
// Each descriptor supplies a row reader and an output mapping. Retain the
// values in LDS across the reduction, including when a destination aliases x.
template<class Row>
__device__ void NormalizeMapped(Row row, unsigned width, float eps,
                                float* values, float* waves) {
  NormalizeValues(
      width, eps, values, waves, [&](std::size_t c) { return row.Read(c); },
      [&](std::size_t c, float, float unit) { row.Store(c, unit); });
}
template<class Rows>
__global__ void MappedRows(Rows jobs, unsigned width, float eps) {
  extern __shared__ float values[];
  __shared__ float waves[8];
  NormalizeMapped(jobs.Row(blockIdx.x, blockIdx.y), width, eps, values, waves);
}
}  // namespace gufo::hip::norm
