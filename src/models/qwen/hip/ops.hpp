#ifndef GUFO_MODELS_QWEN_HIP_OPS_HPP_
#define GUFO_MODELS_QWEN_HIP_OPS_HPP_

// Compatibility umbrella. New call sites should include the narrow operation
// family they use.
#include "src/families/qwen/vision/token_ops.hpp"
#include "src/kernels/rocm/gemm/projection_ops.hpp"
#include "src/kernels/rocm/norm/projection_ops.hpp"
#include "src/kernels/rocm/rotation/ops.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"

#endif  // GUFO_MODELS_QWEN_HIP_OPS_HPP_
