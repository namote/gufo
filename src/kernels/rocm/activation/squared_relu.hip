#include <algorithm>
#include <stdexcept>

#include "src/kernels/rocm/activation/squared_relu.hpp"

namespace gufo::hip::activation {
namespace {
__global__ void ClampedSquaredReluKernel(const float* in, float* out,
                                         __half* half, std::size_t rows,
                                         std::size_t width,
                                         std::size_t input_stride,
                                         float clamp) {
  const std::size_t col = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= width)
    return;
  // Rows past the grid's y extent (the launch limit) stride by gridDim.y.
  for (std::size_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const std::size_t dst = row * width + col;
    const float y = ClampedSquaredRelu(in[row * input_stride + col], clamp);
    if (out)
      out[dst] = y;
    if (half)
      half[dst] = __float2half_rn(y);
  }
}
}  // namespace

void ClampedSquaredReluRows(const float* in, float* out, __half* half,
                            std::size_t rows, std::size_t width,
                            std::size_t input_stride, float clamp,
                            hipStream_t stream) {
  if (!(clamp > 0.F) || input_stride < width)
    throw std::invalid_argument("clamped squared ReLU: bad clamp or stride");
  if (rows && width && (out || half))
    ClampedSquaredReluKernel<<<
        dim3((width + 255) / 256, unsigned(std::min<std::size_t>(rows, 65535))),
        256, 0, stream>>>(in, out, half, rows, width, input_stride, clamp);
}

}  // namespace gufo::hip::activation
