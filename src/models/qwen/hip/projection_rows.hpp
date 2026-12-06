#pragma once
#include "src/models/qwen/hip/exl3_dispatch.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
namespace gufo::hip {
// A bound matrix and dense FP32 rows. Decode, prompt, and verify supply
// different buffer views to the same projection families.
struct QwenProjectionRows {
  const models::QwenTensorRef& w;
  const float* x;
  float* y;
  unsigned rows, m, k;
  hipStream_t stream;
  const quant::exl3::ReferenceScratch* scratch;
  void Bf16() {
    LaunchExactBf16GEMMFp32SmallBatch(w.data, x, y, rows, m, k, stream);
  }
  void Quant() {
    LaunchBatchedQuantGEMMFp32(w.type, w.data, x, y, rows, m, k, stream);
  }
  void Gemv() {
    for (std::size_t i = 0; i < rows; ++i)
      LaunchGEMV(w.data, w.type, x + i * k, y + i * m, m, k, stream);
  }
  template<Exl3Pass pass>
  void Exl3() {
    LaunchExl3Projection(w, x, rows, y, scratch, stream, 0, 0, pass);
  }
};
}  // namespace gufo::hip
