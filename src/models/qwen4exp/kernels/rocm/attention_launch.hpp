#pragma once

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::rocm {

using hip::attention::PerQueryLaunch;
using hip::attention::ResolvePerQuery;
using hip::attention::ResolveWmmaAttention;
using hip::attention::WmmaLaunch;

using hip::kv::KvarnQuantizers;
using hip::kv::ResolveKvarnQuantizers;

}  // namespace gufo::models::qwen4exp::rocm
