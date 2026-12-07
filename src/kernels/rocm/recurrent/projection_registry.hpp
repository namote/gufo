#pragma once

#include <optional>

#include "src/core/weights/kernel_registry.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"

namespace gufo::hip::recurrent {

struct ProjectionShape {
  unsigned rows, cols, conv_channels, conv_taps;
};

constexpr bool SsmFusedConvSupported(unsigned rows, unsigned cols,
                                     unsigned channels) noexcept {
  return cols && cols % 32 == 0 && channels && channels % 128 == 0 &&
         channels < rows && rows % 4 == 0;
}

template<class Kernel>
using ProjectionRegistry =
    core::weights::KernelRegistry<ProjectionShape, Kernel,
                                  std::optional<core::GgmlType>>;

template<class Kernel>
constexpr auto DeltaConvolutionEntry(Kernel kernel) {
  return typename ProjectionRegistry<Kernel>::Entry{
      {"delta_convolution", core::GgmlType::kQ8_0, "whole_convolution_tiles"},
      [](ProjectionShape s) {
        return s.conv_taps == kSsmConvTaps &&
               SsmFusedConvSupported(s.rows, s.cols, s.conv_channels);
      },
      kernel};
}

template<class Kernel>
constexpr auto DeltaTiledOutputEntry(Kernel kernel) {
  return typename ProjectionRegistry<Kernel>::Entry{
      {"delta_output", core::GgmlType::kQ8_0, "tiled_rows"},
      [](ProjectionShape s) { return s.rows && s.cols && s.cols % 32 == 0; },
      kernel};
}

}  // namespace gufo::hip::recurrent
