#pragma once

#include <hip/hip_runtime.h>

#include <type_traits>

#include "src/kernels/rocm/attention/rope.hpp"

namespace gufo::hip::attention {

static_assert(std::is_trivially_copyable_v<YarnRope> && sizeof(YarnRope) == 20);

struct RotaryPhase {
  float sine, cosine;

  __device__ float2 Rotate(float lo, float hi) const {
    return {__fmaf_rn(lo, cosine, -__fmul_rn(hi, sine)),
            __fmaf_rn(lo, sine, __fmul_rn(hi, cosine))};
  }
};

__device__ inline RotaryPhase CoordinatePhase(float theta, unsigned width,
                                              unsigned pair, float coordinate,
                                              const YarnRope* yarn = nullptr) {
  float freq = powf(theta, -2.F * float(pair) / float(width));
  if (yarn)
    freq = __fmul_rn(freq, YarnPairMultiplier(*yarn, pair));
  RotaryPhase phase;
  sincosf(coordinate * freq, &phase.sine, &phase.cosine);
  if (yarn) {
    phase.sine = __fmul_rn(phase.sine, yarn->mscale);
    phase.cosine = __fmul_rn(phase.cosine, yarn->mscale);
  }
  return phase;
}

__device__ inline RotaryPhase HeadPhase(float theta, unsigned width,
                                        unsigned pair, unsigned position,
                                        const DeviceRope* rope,
                                        const YarnRope* yarn = nullptr) {
  return CoordinatePhase(theta, width, pair, RopePosition(rope, position, pair),
                         yarn);
}

}  // namespace gufo::hip::attention
