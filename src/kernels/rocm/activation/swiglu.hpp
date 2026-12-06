#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/activation/sigmoid.hpp"

namespace gufo::hip::activation {

void SwiGlu(const float* gate, const float* up, float* out, hip_bfloat16* bf16,
            size_t rows, size_t width, size_t input_stride, hipStream_t stream,
            __half* half = nullptr);
}  // namespace gufo::hip::activation
