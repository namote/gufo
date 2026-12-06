#pragma once

#include "src/kernels/rocm/attention/device.hpp"

namespace gufo::hip::norm {

__device__ inline float ScaleFromEnergy(float energy, std::size_t width,
                                        float epsilon) {
  return rsqrtf(energy / static_cast<float>(width) + epsilon);
}

__device__ inline float InverseRms(float partial_energy, std::size_t width,
                                   float epsilon, float* waves) {
  return ScaleFromEnergy(attention::BlockSum(partial_energy, waves), width,
                         epsilon);
}
}  // namespace gufo::hip::norm
