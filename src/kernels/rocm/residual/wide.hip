#include "src/kernels/rocm/residual/wide.hpp"

#include <stdexcept>

#include "src/kernels/rocm/norm/rows.hpp"
#include "src/kernels/rocm/residual/wide_device.hpp"

namespace gufo::hip::residual {
namespace {

constexpr unsigned kWriteThreads = 256;

// One block per (row, width chunk), chunks of a row adjacent: one thread per
// element updates every stream.
template<class T>
__global__ void WideWriteKernel(WideWrite<T> write, const float* update,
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

template<class F>
void WithStreamType(StreamType type, F&& f) {
  switch (type) {
    case StreamType::kBF16:
      return f.template operator()<hip_bfloat16>();
    case StreamType::kF16:
      return f.template operator()<_Float16>();
    case StreamType::kF32:
      return f.template operator()<float>();
  }
  throw std::invalid_argument("unknown wide residual stream type");
}

}  // namespace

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
  WithStreamType(s.type, [&]<class T>() {
    const WideMix<T> mix{static_cast<const T*>(s.data), read, s.row_stride,
                         s.stream_stride, s.streams};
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
  WithStreamType(s.type, [&]<class T>() {
    const WideWrite<T> write{static_cast<T*>(s.data), decay, gain,
                             s.row_stride, s.stream_stride, s.streams};
    WideWriteKernel<T><<<blocks, kWriteThreads, 0, stream>>>(
        write, update, update_stride, extra, extra_stride, s.width, chunks);
  });
}

}  // namespace gufo::hip::residual
