#pragma once
#include "src/kernels/rocm/elementwise/transform.hpp"

namespace gufo::hip::vision {
__device__ inline uint2 PatchCoordinate(unsigned token, unsigned grid_width,
                                        unsigned merge) {
  const unsigned area = merge * merge, group = token / area;
  return {group % (grid_width / merge) * merge + token % merge,
          group / (grid_width / merge) * merge + token % area / merge};
}
// Per-channel normalization and temporal frames are independent of patch
// ordering. Temporal frame t reads `pixels + t * frame_stride`; a zero stride
// replicates one image over all frames. A partial patch reads the caller's
// padding value.
template<class T, class Normalize, class Pixel>
void Patchify(const Pixel* pixels, T* patches, unsigned width, unsigned height,
              unsigned grid_width, unsigned size, unsigned frames,
              unsigned merge, unsigned begin, unsigned rows, float fill,
              hipStream_t stream, Normalize normalize,
              size_t frame_stride = 0) {
  const unsigned plane = size * size, inner = 3 * frames * plane;
  elementwise::Transform(
      size_t(rows) * inner, stream, [=] __device__(size_t i) {
        const auto cell = PatchCoordinate(begin + i / inner, grid_width, merge);
        const unsigned e = i % inner, c = e / (frames * plane),
                       t = (e / plane) % frames,
                       y = cell.y * size + (e % plane) / size,
                       x = cell.x * size + e % size;
        const float value = (x < width && y < height)
                                ? float(pixels[t * frame_stride +
                                               (size_t(y) * width + x) * 3 + c])
                                : fill;
        patches[i] = T(normalize(value, c));
      });
}
// Align-corners and pixel-center interpolation share the same table reads.
// Rounding of coefficients and partial sums follows the stored table dtype.
template<class T, class Round>
__device__ float Position(const T* table, unsigned c, unsigned hidden,
                          uint2 cell, unsigned grid_width, unsigned grid_height,
                          unsigned side, bool corners, Round round) {
  const auto coordinate = [&](unsigned p, unsigned dim) {
    return corners
               ? (dim > 1 ? float(p) * float(side - 1) / float(dim - 1) : 0.F)
               : (float(p) + .5F) * float(side) / float(dim) - .5F;
  };
  const float x = fminf(fmaxf(coordinate(cell.x, grid_width), 0.F),
                        float(side - 1)),
              y = fminf(fmaxf(coordinate(cell.y, grid_height), 0.F),
                        float(side - 1));
  const unsigned x0 = x, y0 = y, x1 = min(x0 + 1, side - 1),
                 y1 = min(y0 + 1, side - 1);
  const float dx = x - x0, dy = y - y0;
  const auto term = [&](unsigned xx, unsigned yy, float weight) {
    return round(float(table[(size_t(yy) * side + xx) * hidden + c]) *
                 round(weight));
  };
  float p = term(x0, y0, (1 - dx) * (1 - dy));
  p = round(p + term(x1, y0, dx * (1 - dy)));
  p = round(p + term(x0, y1, (1 - dx) * dy));
  return round(p + term(x1, y1, dx * dy));
}
// A merge flattens either [patch,channel] or [channel,patch].
template<bool ChannelFirst = false, class T>
void MergePatches(const float* x, T* dst, unsigned width, unsigned hidden,
                  unsigned merge, unsigned first, unsigned out_stride,
                  size_t total, hipStream_t stream) {
  const size_t features = size_t(merge) * merge * hidden;
  elementwise::Transform(total, stream, [=] __device__(size_t i) {
    const auto cell = PatchCoordinate(i / hidden, width, merge);
    const auto col =
        ChannelFirst ? (i % hidden) * merge * merge + (i % features) / hidden
                     : i % features;
    dst[(i / features) * out_stride + col] =
        T(x[(size_t(first) + cell.y * width + cell.x) * hidden + i % hidden]);
  });
}
// Broadcast selected visual rows across the residual streams.
inline void InjectRows(hipStream_t stream, float* hidden,
                       const float* embedding, std::uint32_t rows,
                       std::uint32_t width, std::uint32_t hc) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * width * hc, stream, [=] __device__(size_t i) {
        const auto row = i / (width * hc);
        hidden[i] = embedding[row * width + i % width];
      });
}
}  // namespace gufo::hip::vision
