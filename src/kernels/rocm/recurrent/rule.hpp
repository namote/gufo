#pragma once

#include <hip/hip_runtime.h>

namespace gufo::hip::recurrent {

// One gated delta update. Inputs may already be normalized, or a row tile
// may apply the key scale after reducing its dot. The latter also factors
// (S' q) into (decayed S q) + gain * (k q) to avoid rereading the state.
struct DeltaRule {
  float decay, beta;

  __device__ float DecayState(float state) const {
#pragma clang fp reassociate(off) contract(off)
    return state * decay;
  }
  __device__ float4 DecayState(float4 s) const {
    return {DecayState(s.x), DecayState(s.y), DecayState(s.z), DecayState(s.w)};
  }
  __device__ static float Dot(float state, float operand) {
    return state * operand;
  }
  __device__ static float Dot(float4 state, float4 operand) {
    return Dot(state.x, operand.x) + Dot(state.y, operand.y) +
           Dot(state.z, operand.z) + Dot(state.w, operand.w);
  }
  __device__ static float Error(float value, float prediction) {
#pragma clang fp reassociate(off) contract(off)
    return value - prediction;
  }
  __device__ float Gain(float error) const {
#pragma clang fp reassociate(off) contract(off)
    return beta * error;
  }

  // Replay receives the recorded error and reconstructs the very same
  // gain, with one rounding for the decay and one FMA for the correction.
  __device__ static float Correct(float decayed, float key, float gain) {
#pragma clang fp reassociate(off) contract(off)
    return __builtin_fmaf(gain, key, decayed);
  }
  __device__ static float4 Correct(float4 decayed, float4 key, float gain) {
    return {Correct(decayed.x, key.x, gain), Correct(decayed.y, key.y, gain),
            Correct(decayed.z, key.z, gain), Correct(decayed.w, key.w, gain)};
  }
};
}  // namespace gufo::hip::recurrent
