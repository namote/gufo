#pragma once

#include "src/kernels/rocm/attention/rope.hpp"

namespace gufo::models::qwen::vision {

using hip::attention::DeviceRope;
#if defined(__HIPCC__)
using hip::attention::RopePosition;
#endif

}  // namespace gufo::models::qwen::vision
