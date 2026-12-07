#pragma once
#include <hip/hip_runtime.h>

#include <cmath>

namespace gufo::hip::linear_sampling {
template<class Real>
struct LinearWeights {
  Real maximum, temperature, floor;
  __device__ LinearWeights(Real m, Real t, Real min_p,
                           Real minimum_temperature = 0)
      : maximum(m),
        temperature(fmax(t, minimum_temperature)),
        floor(min_p > 0 ? m + t * log(min_p) : -INFINITY) {}
  __device__ Real operator()(float x) const {
    return isfinite(x) && Real(x) >= floor
               ? exp((Real(x) - maximum) / temperature)
               : Real(0);
  }
};

}  // namespace gufo::hip::linear_sampling
