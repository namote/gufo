#include "src/kernels/rocm/residual/wide.hpp"

#include <stdexcept>

#include "src/kernels/rocm/elementwise/transform.hpp"
#include "src/kernels/rocm/norm/rows.hpp"
#include "src/kernels/rocm/residual/wide_device.hpp"

namespace gufo::hip::residual {
namespace {

constexpr unsigned kWriteThreads = 256;

// One block per (row, width chunk), chunks of a row adjacent: one thread per
// element updates every stream.
template<class T, unsigned Count>
__global__ void WideWriteKernel(WideWrite<T, Count> write, const float* update,
                                std::size_t update_stride, const float* extra,
                                std::size_t extra_stride, std::uint32_t width,
                                std::uint32_t chunks) {
  const std::size_t row = blockIdx.x / chunks;
  const std::uint32_t c = blockIdx.x % chunks * blockDim.x + threadIdx.x;
  if (c >= width)
    return;
  float u = update[row * update_stride + c];
  if (extra)
    u = __fadd_rn(u, extra[row * extra_stride + c]);
  write(row, c, u);
}

// Stream counts up to this take the compile-time operators (WideMix
// Count); more streams take the run-time loop.
constexpr unsigned kWideUnrolled = 4;

template<class T, class F>
void WithStreamCount(std::uint32_t count, F&& f) {
  switch (count) {
    case 1:
      return f.template operator()<T, 1>();
    case 2:
      return f.template operator()<T, 2>();
    case 3:
      return f.template operator()<T, 3>();
    case kWideUnrolled:
      return f.template operator()<T, kWideUnrolled>();
    default:
      return f.template operator()<T, 0>();
  }
}

template<class F>
void WithStreamType(StreamType type, std::uint32_t count, F&& f) {
  switch (type) {
    case StreamType::kBF16:
      return WithStreamCount<hip_bfloat16>(count, f);
    case StreamType::kF16:
      return WithStreamCount<_Float16>(count, f);
    case StreamType::kF32:
      return WithStreamCount<float>(count, f);
  }
  throw std::invalid_argument("unknown wide residual stream type");
}

}  // namespace

void LaunchStreamMean(const float* residual, float* output, std::size_t rows,
                      std::uint32_t streams, std::uint32_t width,
                      std::size_t output_stride, hipStream_t stream) {
  if (!streams || !width || output_stride < width)
    throw std::invalid_argument("invalid residual mean shape");
  elementwise::Transform(rows * width, stream, [=] __device__(std::size_t i) {
    const auto row = i / width;
    const auto column = i % width;
    const auto* first = residual + row * streams * width + column;
    float sum = 0;
    for (std::uint32_t s = 0; s < streams; ++s)
      sum += first[std::size_t{s} * width];
    output[row * output_stride + column] = sum / static_cast<float>(streams);
  });
}

void LaunchWideRead(const WideStreams& s, const float* read,
                    const float* weight, float eps, std::size_t rows,
                    const WideReadOutput& out, hipStream_t stream) {
  if (!WideReadShape(s.streams, s.width) || (out.q8 && !WideReadQ8(s.width)) ||
      (out.half && out.half_layout == HalfLayout::kFragments &&
       !HalfFragmentWidth(s.width)))
    throw std::invalid_argument("wide residual read shape");
  if (!out.f32 && !out.half && !out.q8)
    throw std::invalid_argument("wide residual read has no output");
  if (!rows)
    return;
  WithStreamType(s.type, s.streams, [&]<class T, unsigned Count>() {
    const WideMix<T, Count> mix{static_cast<const T*>(s.data), read,
                                s.row_stride, s.stream_stride, s.streams};
    norm::RmsRows<true>(nullptr, 0, weight, out.f32,
                        out.f32_stride ? out.f32_stride : s.width, s.width,
                        rows, eps, stream, static_cast<_Float16*>(out.half),
                        nullptr, 1, nullptr, nullptr, nullptr, out.q8,
                        out.half_layout, mix);
  });
}

void LaunchWideWrite(const WideStreams& s, const float* decay,
                     const float* gain, const float* update,
                     std::size_t update_stride, const float* extra,
                     std::size_t extra_stride, std::size_t rows,
                     hipStream_t stream) {
  if (!WideWriteShape(s.streams, s.width))
    throw std::invalid_argument("wide residual write shape");
  if (!rows)
    return;
  const std::uint32_t chunks = (s.width + kWriteThreads - 1) / kWriteThreads;
  const auto blocks = static_cast<unsigned>(rows * chunks);
  WithStreamType(s.type, s.streams, [&]<class T, unsigned Count>() {
    const WideWrite<T, Count> write{static_cast<T*>(s.data), decay, gain,
                                    s.row_stride, s.stream_stride, s.streams};
    WideWriteKernel<T, Count><<<blocks, kWriteThreads, 0, stream>>>(
        write, update, update_stride, extra, extra_stride, s.width, chunks);
  });
}

}  // namespace gufo::hip::residual
