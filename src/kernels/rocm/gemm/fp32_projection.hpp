#pragma once
#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
namespace gufo::hip::gemm {
// Packed F16/BF16/F32 weight rows and F32 input rows, with F32 accumulation.
void ProjectFp32(core::GgmlType type, const void* w, const float* x, float* y,
                 std::size_t tokens, std::size_t outputs, std::size_t k,
                 hipStream_t stream);
}  // namespace gufo::hip::gemm
