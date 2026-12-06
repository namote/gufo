#ifndef GUFO_TOOLS_QWEN4EXP_BENCH_EXL3_REFERENCE_HPP_
#define GUFO_TOOLS_QWEN4EXP_BENCH_EXL3_REFERENCE_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/core/quant/exl3/device.hpp"

namespace gufo::bench::exl3 {
using namespace gufo::quant::exl3;

inline void Copy(void* dst, const void* src, std::size_t bytes) {
  const auto status = hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

template<class T>
__global__ void CheckFinite(const T* y, std::size_t count, unsigned* invalid) {
  for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
       i < count; i += std::size_t(blockDim.x) * gridDim.x)
    if (!isfinite(static_cast<float>(y[i])))
      atomicOr(invalid, 1U);
}
// Select one complete output-Hadamard group across each live expert's first
// and last rows. For dense matrices cover all groups across the batch.
struct Samples {
  struct Group {
    std::size_t offset;
    std::vector<float> y;
  };
  std::vector<Group> groups;
  void Add(const DeviceLinear& l, const std::uint16_t* x, unsigned row,
           unsigned column, bool restore, int exponent = 0) {
    constexpr unsigned width = 128;
    const std::size_t words = l.rate.TileWords(), columns = l.n / 16;
    const std::size_t stripe = width / 16 * words;
    std::vector<std::uint16_t> trellis(l.k / 16 * stripe),
        inner(std::size_t(l.k) * width), inputs(l.k);
    const auto status = hipMemcpy2D(
        trellis.data(), stripe * 2, l.trellis + column / 16 * words,
        columns * words * 2, stripe * 2, l.k / 16, hipMemcpyDeviceToHost);
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    DequantInner(trellis.data(), l.k, width, l.rate, l.codebook, inner.data());
    Copy(inputs.data(), x + std::size_t(row) * l.k, l.k * 2);
    std::vector<float> y(width);
    for (unsigned i = 0; i < l.k; ++i) {
      const float xi = HalfToDouble(inputs[i]);
      for (unsigned j = 0; j < width; ++j)
        y[j] = std::fma(
            xi,
            static_cast<float>(HalfToDouble(inner[std::size_t(i) * width + j])),
            y[j]);
    }
    if (restore) {
      HadamardBlocks(std::span<float>(y));
      std::vector<std::uint16_t> scales(width);
      Copy(scales.data(), l.svh + column, width * 2);
      for (unsigned j = 0; j < width; ++j)
        y[j] *= static_cast<float>(HalfToDouble(scales[j]));
    } else if (exponent > 0)
      for (float& v : y)
        v = std::ldexp(v, -exponent);
    groups.push_back({std::size_t(row) * l.n + column, std::move(y)});
  }
  static Samples Dense(const DeviceLinear& l, const std::uint16_t* x,
                       unsigned rows) {
    Samples result;
    for (unsigned j = 0; j < l.n; j += 128) {
      const unsigned r =
          (rows - 1) * std::size_t(j) / std::max(128U, l.n - 128);
      result.Add(l, x, r, j, true);
    }
    return result;
  }
  static Samples Experts(std::span<const DeviceLinear> bank,
                         const std::uint16_t* x,
                         std::span<const unsigned> counts,
                         const int* exponents = nullptr) {
    Samples result;
    unsigned first = 0;
    for (unsigned e = 0; e < counts.size(); ++e) {
      if (!counts[e])
        continue;
      for (unsigned edge = 0; edge < std::min(2U, counts[e]); ++edge) {
        const unsigned row = first + edge * (counts[e] - 1);
        const auto& l = bank[e];
        int exponent = 0;
        if (exponents)
          Copy(&exponent, exponents + row, sizeof(exponent));
        result.Add(l, x, row, ((e + edge) % (l.n / 128)) * 128, false,
                   exponent);
      }
      first += counts[e];
    }
    return result;
  }
  template<class T>
  void Check(const T* y, std::size_t count, const char* name) const {
    unsigned* device = nullptr;
    if (hipMalloc(&device, sizeof(unsigned)) != hipSuccess)
      throw std::runtime_error("EXL3 finite scan allocation");
    const auto reset = hipMemset(device, 0, sizeof(unsigned));
    unsigned invalid = 1;
    if (reset == hipSuccess) {
      CheckFinite<<<256, 256>>>(y, count, device);
      Copy(&invalid, device, sizeof(unsigned));
    }
    if (hipFree(device) != hipSuccess || invalid)
      throw std::runtime_error("nonfinite or unwritten EXL3 output");

    if (groups.empty())
      throw std::runtime_error("empty EXL3 oracle");
    double worst = 0.;
    for (const auto& g : groups) {
      std::vector<T> values(g.y.size());
      Copy(values.data(), y + g.offset, values.size() * sizeof(T));
      double error = 0, energy = 0;
      for (unsigned j = 0; j < values.size(); ++j) {
        const float v = static_cast<float>(values[j]);
        if (!std::isfinite(v) || !std::isfinite(g.y[j]))
          throw std::runtime_error("nonfinite EXL3 sample");
        const auto delta = double(v) - g.y[j];
        error += delta * delta;
        energy += double(g.y[j]) * g.y[j];
      }
      worst = std::max(worst, std::sqrt(error / std::max(energy, 1e-30)));
    }
    std::printf("  %s CPU F32 worst relative L2 %.6g (%zu columns)\n", name,
                worst, groups.size() * 128);
    if (worst > (sizeof(T) == 2 ? 1e-3 : 1e-5))
      throw std::runtime_error("EXL3 output exceeds CPU reference");
  }
};
}  // namespace gufo::bench::exl3
#endif
