#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// Device operators of the wide residual (wide.hpp): `count` streams of
// `width` values per row, stored in T (BF16, FP16 or F32) at
// streams[row * row_stride + s * stream_stride + c]. Coefficients are
// device tables of `count` floats, so the stream count is run-time data.
namespace gufo::hip::residual {

template<class T>
__device__ __forceinline__ float StreamValue(T v) {
  return static_cast<float>(v);
}

// `Count` streams known at compile time (1..4, wide.hip), or zero for the
// run-time `count`. A known count loads every stream value of an element
// before its arithmetic, so a row's loads are in flight together instead of
// one dependent round trip per stream; the arithmetic order is the same.

// The read mix sum_s read[s] * S_s, rounded to BF16 as the definition rounds
// it before its RMSNorm. A norm row source (norm::Normalize).
template<class T, unsigned Count = 0>
struct WideMix {
  const T* streams;
  const float* read;
  std::size_t row_stride, stream_stride;
  std::uint32_t count;
  /// A known count gathers (norm::GatheredSource): the element's stream
  /// values first, the mix after.
  static constexpr unsigned kLoads = Count;
  __device__ void Load(std::size_t row, std::size_t c, float* x) const
    requires(Count != 0)
  {
    const T* p = streams + row * row_stride + c;
#pragma unroll
    for (unsigned s = 0; s < Count; ++s)
      x[s] = StreamValue(p[s * stream_stride]);
  }
  __device__ float Combine(const float* x) const
    requires(Count != 0)
  {
    float mix = 0.F;
#pragma unroll
    for (unsigned s = 0; s < Count; ++s)
      mix = __fmaf_rn(read[s], x[s], mix);
    return static_cast<float>(hip_bfloat16(mix));
  }
  __device__ float operator()(std::size_t row, std::size_t c) const {
    if constexpr (Count != 0) {
      float x[Count];
      Load(row, c, x);
      return Combine(x);
    } else {
      const T* p = streams + row * row_stride + c;
      float mix = 0.F;
      for (std::uint32_t s = 0; s < count; ++s)
        mix = __fmaf_rn(read[s], StreamValue(p[s * stream_stride]), mix);
      return static_cast<float>(hip_bfloat16(mix));
    }
  }
};

// S_s <- S_s * decay[s] + gain[s] * u for one element, in F32 and rounded
// once to the stream type. An epilogue that holds u for (row, c) applies it
// directly.
template<class T, unsigned Count = 0>
struct WideWrite {
  T* streams;
  const float* decay;
  const float* gain;
  std::size_t row_stride, stream_stride;
  std::uint32_t count;
  __device__ void operator()(std::size_t row, std::size_t c, float u) const {
    T* p = streams + row * row_stride + c;
    if constexpr (Count != 0) {
      float x[Count];
#pragma unroll
      for (unsigned s = 0; s < Count; ++s)
        x[s] = StreamValue(p[s * stream_stride]);
#pragma unroll
      for (unsigned s = 0; s < Count; ++s)
        p[s * stream_stride] =
            T(__fmaf_rn(gain[s], u, __fmul_rn(x[s], decay[s])));
    } else {
      for (std::uint32_t s = 0; s < count; ++s) {
        T& v = p[s * stream_stride];
        v = T(__fmaf_rn(gain[s], u, __fmul_rn(StreamValue(v), decay[s])));
      }
    }
  }
};

}  // namespace gufo::hip::residual
