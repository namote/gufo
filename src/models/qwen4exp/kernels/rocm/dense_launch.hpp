#pragma once

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
using SmallGemmLaunch = void (*)(const void*, const float*, float*,
                                 std::uint32_t, std::uint32_t, std::uint32_t,
                                 hipStream_t);
SmallGemmLaunch ResolveSmallGemm(WeightType type);
/// The last argument is the stream's F16 split-K scratch
/// (hip::kF16SplitPartialFloats); BF16 and F32 ignore it.
using PlainPrefillLaunch = bool (*)(const void*, const __half*, float*,
                                    std::size_t, std::size_t, std::size_t,
                                    hipStream_t, float*);
PlainPrefillLaunch ResolvePlainPrefill(WeightType type);
}  // namespace gufo::models::qwen4exp::rocm
