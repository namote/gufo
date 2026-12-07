#pragma once

#include "src/kernels/rocm/w8a8/projection_ops.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::ggml {
using w8a8::HcDownF16Gemm;
using w8a8::HcDownSiluQ8_1;
using w8a8::PrepareHcDecodeKernels;
using w8a8::Q8TiledBytes;
using w8a8::QuantizeHalfQ8_0;
using w8a8::QuantizeQ8Tiled;
using w8a8::W8A8Gemm;
}  // namespace gufo::hip::ggml
