#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace gufo::core {
enum class ImageFilter { Triangle, Bicubic };

// Separable antialiased resize of interleaved RGB8. Triangle accumulates both
// passes in float. Bicubic rounds coefficients to signed fixed point per axis
// and saturates to RGB8 after each pass.
std::vector<std::uint8_t> ResizeRgb(std::span<const std::uint8_t> rgb,
                                    unsigned width, unsigned height,
                                    unsigned out_width, unsigned out_height,
                                    ImageFilter filter);
}  // namespace gufo::core
