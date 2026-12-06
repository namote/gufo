#pragma once

#include "src/core/quant/exl3/device.hpp"

namespace gufo::quant::exl3 {
// F32 arithmetic on a host checkpoint view. The optional half store models
// the input to decode GEMV; the accumulator and output rotation stay F32.
void GemvReferenceF32(const DeviceLinear& linear,
                      std::span<const std::uint32_t> input_blocks,
                      std::span<const std::uint32_t> output_blocks,
                      std::span<const float> x, std::span<float> y,
                      bool decode_storage = false);
}  // namespace gufo::quant::exl3
