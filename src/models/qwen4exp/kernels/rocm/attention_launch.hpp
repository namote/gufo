#pragma once

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::rocm {

using hip::attention::PerQueryLaunch;
using hip::attention::ResolvePerQuery;
using hip::attention::ResolveWmmaAttention;
using hip::attention::WmmaLaunch;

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
