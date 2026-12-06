#pragma once

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::rocm {

using PerQueryLaunch = decltype(&Attention);
PerQueryLaunch ResolvePerQuery(unsigned shape, int kvarn_bits,
                               std::uint32_t heads, std::uint32_t kv_heads,
                               std::uint32_t dim);

using WmmaLaunch = decltype(&WmmaCausalAttention);
// Select the compiled head count, mask and KV representation at plan creation.
// A zero bit width selects FP16. A profile without a WMMA family returns null.
WmmaLaunch ResolveWmmaAttention(route::WmmaPrefill profile, bool masked,
                                int kvarn_bits);

// Entries for the resident KV precision. Both accept nonempty row/group
// ranges; group zero belongs to the unquantized sink.
struct KvarnQuantizers {
  void (*boundary)(const __half*, const __half*, std::uint8_t*,
                   const std::uint32_t*, std::uint32_t, const std::uint32_t*,
                   std::uint32_t, hipStream_t);
  void (*groups)(const __half*, const __half*, std::size_t, std::uint8_t*,
                 std::size_t, const std::uint32_t*, std::uint32_t,
                 std::uint32_t, std::uint32_t, std::uint32_t, hipStream_t,
                 std::uint32_t);
};

KvarnQuantizers ResolveKvarnQuantizers(int bits);

}  // namespace gufo::models::qwen4exp::rocm
