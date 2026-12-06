#ifndef GUFO_MODELS_QWEN_IMAGE_21_HIP_BF16_HPP_
#define GUFO_MODELS_QWEN_IMAGE_21_HIP_BF16_HPP_

#include <hip/hip_bfloat16.h>

#include "src/kernels/rocm/activation/sigmoid.hpp"

namespace gufo::models::qwen_image_21::hip {

using Bf16 = hip_bfloat16;
__device__ inline hip_bfloat16 SiluBf16(hip_bfloat16 x) {
  return hip_bfloat16(
      ::gufo::hip::activation::GatedValue<true>(float(x), float(x)));
}
}  // namespace gufo::models::qwen_image_21::hip
#endif
