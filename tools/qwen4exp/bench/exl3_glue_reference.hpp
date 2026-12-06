#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/core/quant/exl3/device.hpp"

namespace gufo::bench::exl3 {
namespace format = quant::exl3;

template<class T>
std::vector<T> DownloadGlue(const T* device, std::size_t count) {
  std::vector<T> values(count);
  if (count && hipMemcpy(values.data(), device, count * sizeof(T),
                         hipMemcpyDeviceToHost) != hipSuccess)
    throw std::runtime_error("EXL3 glue oracle download failed");
  return values;
}

// Check every row relative to its own signal. Packed rows are derived on the
// CPU by a stable partition of the original assignment IDs.
class GlueReference {
public:
  GlueReference(std::span<const int> ids, unsigned experts, unsigned used)
      : slots_(experts), used_(used) {
    for (unsigned slot = 0; slot < ids.size(); ++slot)
      slots_.at(ids[slot]).push_back(slot);
  }
  void Rotation(std::span<const format::DeviceLinear> bank,
                std::span<const float> x, unsigned width,
                const uint16_t* baseline, const uint16_t* candidate) const {
    Check(width, baseline, candidate, nullptr, nullptr,
          [&](unsigned expert, unsigned) {
            auto signs = DownloadGlue(bank[expert].suh, width);
            return [&, signs = std::move(signs), expert](unsigned row,
                                                         std::span<float> y) {
              const auto token = slots_[expert][row] / used_;
              for (unsigned j = 0; j < width; ++j)
                y[j] = x[std::size_t(token) * width + j] *
                       float(format::HalfToDouble(signs[j]));
              format::HadamardBlocks(y);
            };
          });
  }
  void Activation(std::span<const format::DeviceLinear> gate,
                  std::span<const format::DeviceLinear> up,
                  std::span<const format::DeviceLinear> down, unsigned width,
                  const uint16_t* gate_y, const uint16_t* up_y,
                  const uint16_t* baseline, const uint16_t* candidate,
                  const int* base_exponents,
                  const int* candidate_exponents) const {
    Check(
        width, baseline, candidate, base_exponents, candidate_exponents,
        [&](unsigned expert, unsigned first) {
          const auto size = slots_[expert].size() * width;
          auto g = DownloadGlue(gate_y + std::size_t(first) * width, size);
          auto u = DownloadGlue(up_y + std::size_t(first) * width, size);
          auto gs = DownloadGlue(gate[expert].svh, width),
               us = DownloadGlue(up[expert].svh, width),
               ds = DownloadGlue(down[expert].suh, width);
          return [&, g = std::move(g), u = std::move(u), gs = std::move(gs),
                  us = std::move(us), ds = std::move(ds),
                  other = std::vector<float>(width)](
                     unsigned row, std::span<float> y) mutable {
            for (unsigned j = 0; j < width; ++j) {
              y[j] =
                  float(format::HalfToDouble(g[std::size_t(row) * width + j]));
              other[j] =
                  float(format::HalfToDouble(u[std::size_t(row) * width + j]));
            }
            format::HadamardBlocks(y);
            format::HadamardBlocks(std::span(other));
            for (unsigned j = 0; j < width; ++j) {
              const float a = y[j] * float(format::HalfToDouble(gs[j]));
              const float b = other[j] * float(format::HalfToDouble(us[j]));
              y[j] = (a / (1.0f + std::exp(-a))) * b *
                     float(format::HalfToDouble(ds[j]));
            }
            format::HadamardBlocks(y);
          };
        });
  }

private:
  std::vector<std::vector<unsigned>> slots_;
  unsigned used_;
  template<class Reference>
  void Check(unsigned width, const uint16_t* baseline,
             const uint16_t* candidate, const int* base_exp,
             const int* candidate_exp, Reference reference) const {
    double worst[2]{};
    unsigned first = 0;
    for (unsigned e = 0; e < slots_.size(); ++e) {
      const auto count = slots_[e].size();
      if (!count)
        continue;
      auto expected = reference(e, first);
      std::vector<float> row(width);
      const auto size = count * width;
      const auto offset = std::size_t(first) * width;
      const std::vector<uint16_t> values[]{
          DownloadGlue(baseline + offset, size),
          DownloadGlue(candidate + offset, size)};
      const std::vector<int> exponents[]{
          base_exp ? DownloadGlue(base_exp + first, count) : std::vector<int>{},
          candidate_exp ? DownloadGlue(candidate_exp + first, count)
                        : std::vector<int>{}};
      for (unsigned r = 0; r < count; ++r) {
        expected(r, row);
        for (unsigned i = 0; i < 2; ++i) {
          const int exp = exponents[i].empty() ? 0 : exponents[i][r];
          if (exp < -1 || exp > 10)
            throw std::runtime_error("invalid EXL3 power-of-two scale");
          double error = 0, energy = 0;
          for (unsigned j = 0; j < width; ++j) {
            const auto bits = values[i][std::size_t(r) * width + j];
            const float value = std::ldexp(float(format::HalfToDouble(bits)),
                                           -std::max(0, exp));
            if (!std::isfinite(value) || !std::isfinite(row[j]))
              throw std::runtime_error("nonfinite EXL3 glue row");
            if (exp >= 0 && !exponents[i].empty() && (bits & 0x7fffU) &&
                (bits & 0x7fffU) < 0x400U)
              throw std::runtime_error(
                  "packed EXL3 dot input contains a subnormal");
            const double delta = double(value) - row[j];
            error += delta * delta;
            energy += double(row[j]) * row[j];
          }
          // One final FP16 store plus F32 rotation and SwiGLU. Near zero,
          // FP16 has an absolute half-ULP of 2^-25.
          const double budget = std::ldexp(std::sqrt(energy), -10) +
                                std::ldexp(std::sqrt(double(width)), -25);
          worst[i] = std::max(worst[i], std::sqrt(error) / budget);
        }
      }
      first += count;
    }
    std::printf(
        "CPU F32 maximum row error / FP16 rounding budget: baseline %.6g, "
        "candidate %.6g\n",
        worst[0], worst[1]);
    if (!first || worst[0] > 1 || worst[1] > 1)
      throw std::runtime_error("EXL3 glue exceeds its CPU rounding budget");
  }
};

}  // namespace gufo::bench::exl3
