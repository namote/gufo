#include <algorithm>
#include <stdexcept>

#include "src/kernels/rocm/activation/squared_relu.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"

namespace gufo::hip::activation {
namespace {
__global__ void ClampedSquaredReluKernel(const float* in, float* out,
                                         __half* half, std::size_t rows,
                                         std::size_t width,
                                         std::size_t input_stride,
                                         float clamp, void* q8_rows) {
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
    // A wave holds 32 consecutive columns: one Q8_1 block.
    if (q8_rows)
      w8a8::QuantizeQ8_1Lane(y, q8_rows, dst);
  }
}
}  // namespace

void ClampedSquaredReluRows(const float* in, float* out, __half* half,
                            std::size_t rows, std::size_t width,
                            std::size_t input_stride, float clamp,
                            hipStream_t stream, void* q8_rows) {
  if (!(clamp > 0.F) || input_stride < width)
    throw std::invalid_argument("clamped squared ReLU: bad clamp or stride");
  if (q8_rows && width % 32)
    throw std::invalid_argument(
        "clamped squared ReLU: packed Q8_1 rows take whole 32-value blocks");
  if (rows && width && (out || half || q8_rows))
    ClampedSquaredReluKernel<<<
        dim3((width + 255) / 256, unsigned(std::min<std::size_t>(rows, 65535))),
        256, 0, stream>>>(in, out, half, rows, width, input_stride, clamp,
                          q8_rows);
}

}  // namespace gufo::hip::activation
