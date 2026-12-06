#pragma once
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/moe/rows.hpp"
namespace gufo::hip::moe {
enum class LowBit { Q8, NVFP4 };
struct CompactRows {
  int *sorted, *ue, *ub, *un, *nd;
  void* qx;
};
struct PackedRows {
  const int *count, *expert, *first, *rows, *tokens, *pairs;
  const float* weights;
};
void ResidualExperts(hipStream_t, LowBit, bool gate, const void* w,
                     const float* scales, Rows layout, CompactRows groups,
                     const float* route, float* output, unsigned channels,
                     unsigned k, const float* x, float beta, float linear_beta);
void HalfExperts(hipStream_t, LowBit, bool gate, const void* w,
                 const float* scales, const void* input, void* output,
                 PackedRows rows, Rows layout, unsigned max_items,
                 unsigned channels, unsigned k, float beta, float linear_beta);
void SituPairs(hipStream_t, const float* gu, float* out, unsigned channels,
               unsigned rows, float beta, float linear_beta);
void CombinedConv(hipStream_t, const float* pairs, float* state,
                  const float* taps, float* cur, unsigned tokens,
                  unsigned channels, unsigned used, float scale);
void SaveCombinedHistory(hipStream_t, const float* pairs,
                         const float* old_state, float* state, unsigned tokens,
                         unsigned channels, unsigned used);
}  // namespace gufo::hip::moe
