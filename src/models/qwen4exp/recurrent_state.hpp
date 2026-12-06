#pragma once
#include "src/kernels/rocm/recurrent/state_format.hpp"

namespace gufo::models::qwen4exp::rocm {
using hip::recurrent::GdnStateElementBytes;
using hip::recurrent::GdnStateFormat;
using hip::recurrent::GdnStateFormatName;
}  // namespace gufo::models::qwen4exp::rocm
