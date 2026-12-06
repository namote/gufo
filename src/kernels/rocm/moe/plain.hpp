#pragma once
#include <stdexcept>

#include "src/kernels/rocm/moe/dispatch.hpp"
#include "src/kernels/rocm/moe/mapped_dot.hpp"
namespace gufo::hip::moe {
struct FloatInputs {
  const float* x;
  template<unsigned N, class Weight>
  __device__ void DotRows(Weight weight, const void* w, size_t row, unsigned k,
                          const unsigned (&tokens)[N], unsigned count,
                          size_t ldx, float (&sums)[N]) const {
    for (unsigned i = threadIdx.x % 32;
         i < (k + Weight::width - 1) / Weight::width; i += 32) {
      float values[Weight::width];
      weight.Read(w, row, i, k, values);
#pragma unroll
      for (unsigned t = 0; t < N; ++t) {
        if (t >= count)
          break;
        const auto* a = x + size_t(tokens[t]) * ldx + i * Weight::width;
        float partial = 0;
#pragma unroll
        for (unsigned j = 0; j < Weight::width && i * Weight::width + j < k;
             ++j)
          partial = __builtin_fmaf(a[j], values[j], partial);
        sums[t] += partial;
      }
    }
#pragma unroll
    for (unsigned t = 0; t < N; ++t)
      if (t < count)
        for (int d = 16; d; d /= 2)
          sums[t] += __shfl_xor(sums[t], d, 32);
  }
  template<class Weight>
  __device__ float Dot(Weight weight, const void* w, size_t row, unsigned k,
                       unsigned token, size_t ldx) const {
    const unsigned tokens[]{token};
    float sum[1]{};
    DotRows(weight, w, row, k, tokens, 1, ldx, sum);
    return sum[0];
  }
};
template<class T>
struct ScalarWeight {
  static constexpr unsigned width = 16 / sizeof(T);
  __device__ void Read(const void* w, size_t row, unsigned i, unsigned k,
                       float* values) const {
    const auto* p = static_cast<const T*>(w) + row * k;
    for (unsigned j = 0; j < width; ++j)
      values[j] = i * width + j < k ? float(p[i * width + j]) : 0.f;
  }
};
template<class Weight, bool Active = false>
void ProjectPlain(Weight weight, const void* w, const float* x, float* out,
                  unsigned m, unsigned k, Rows map, unsigned jobs,
                  hipStream_t stream, ActiveGroups groups = {}) {
  if constexpr (Active)
    if (!groups.sorted || !groups.first || !groups.size || !groups.expert ||
        !groups.count)
      throw std::invalid_argument("missing compact expert groups");
  if (!Dispatch(map, m, k, [&](const Rows& normalized) {
        MappedRows<Weight, FloatInputs, Active>
            <<<dim3(jobs, (m + 7) / 8), 256, 0, stream>>>(
                w, nullptr, {x}, out, nullptr, m, k, normalized, weight,
                groups);
        return true;
      }))
    throw std::invalid_argument("invalid expert row shape");
}
}  // namespace gufo::hip::moe
