#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::hip::ggml {
struct SketchGroup {
  std::uint32_t words[2];
};
hipError_t EncodeSketch(const void* weights, SketchGroup* codes,
                        std::uint8_t* scales, float* row_scales,
                        std::size_t rows, unsigned k, hipStream_t stream);
// A 2-bit K32 row sketch screens candidates; surviving Q4_K rows are
// projected against the original activation. Other rows receive -infinity.
hipError_t SketchRows(const SketchGroup* codes, const std::uint8_t* scales,
                      const float* row_scales, const void* weights,
                      const float* x, float* logits, std::uint32_t* maximum,
                      unsigned rows, unsigned k, float margin,
                      hipStream_t stream);
hipError_t PrepareSketch();
}  // namespace gufo::hip::ggml
