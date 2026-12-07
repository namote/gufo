#ifndef GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_KERNELS_INTERNAL_HPP_
#define GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_KERNELS_INTERNAL_HPP_

// Private to the kernels/rocm/*.hip.cpp translation units: the device helpers,
// layouts and launch constants more than one of them uses. They stay in the
// anonymous namespace, as when the kernels shared one file, so kernel names and
// code are unchanged.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "src/core/quant/exl3/trellis.hpp"
#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/kv/kv_read.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/mtp_sampling.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {

using hip::attention::kThreads;

using hip::attention::KvWriteRow;

using hip::attention::SigmoidF;

__device__ __forceinline__ float SoftplusF(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}
using ::gufo::hip::XorLane;
using hip::activation::SiluF;

using hip::attention::WaveSum;

using hip::attention::BlockMax;
using hip::attention::BlockSum;

using ::gufo::hip::kQ8ActScaleOffset;
using ::gufo::hip::kQ8ActTileBytes;
using ::gufo::hip::kQ8ActTileTokens;
using ::gufo::hip::Q8ActTile;

// F16 WMMA fragments (wave32): sixteen halves per lane, eight F32
// accumulators per lane.
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// BF16 fragments carry the same sixteen 16-bit lanes.
using v16bf = __attribute__((ext_vector_type(16))) __bf16;

__device__ __forceinline__ v8f WmmaBf16(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(v16bf, a), __builtin_bit_cast(v16bf, b), c);
}

using hip::attention::Blocks;
using hip::attention::SyncLds;

using ::gufo::hip::Q8_0Block;

using hip::attention::DenseWeight;
using hip::attention::ProjectRow;

using hip::attention::FusedClear;
using hip::attention::FusedDone;
using hip::attention::FusedWait;

}  // namespace

/// HcMixF16Gemm's inject logits only: HcMixEpilogueF16Kernel without the mix
/// outputs (hc.hip.cpp), for the GEMM in dense_gemm.hip.cpp.
void HcMixInjectF16(const __half* xn, const float* inject_w, float* inject,
                    std::uint32_t n_tokens, std::uint32_t hidden,
                    hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_KERNELS_INTERNAL_HPP_
