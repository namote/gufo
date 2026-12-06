#pragma once

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
using SmallGemmLaunch = void (*)(const void*, const float*, float*,
                                 std::uint32_t, std::uint32_t, std::uint32_t,
                                 hipStream_t);
SmallGemmLaunch ResolveSmallGemm(WeightType type, bool stable);
using PlainPrefillLaunch = bool (*)(const void*, const __half*, float*,
                                    std::size_t, std::size_t, std::size_t,
                                    hipStream_t);
PlainPrefillLaunch ResolvePlainPrefill(WeightType type, std::size_t m,
                                       std::size_t k);
}  // namespace gufo::models::qwen4exp::rocm
