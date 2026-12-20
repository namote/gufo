#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/gemm/half_fragments.hpp"
#include "src/kernels/rocm/residual/shape.hpp"

// Wide residual streams: each row holds `streams` gated copies of the hidden
// state. A sublayer reads sum_s read[s] * S_s (rounded to BF16) through its
// RMSNorm, and writes its output u back as
// S_s <- S_s * decay[s] + gain[s] * u. The coefficients come from the
// checkpoint's logits at load (families/decoder/residual.hpp) and live in
// small device tables, so stream count and width are run-time arguments.
namespace gufo::hip::residual {

/// Storage of the streams: BF16 by definition; FP16 and F32 for measurement.
enum class StreamType { kBF16, kF16, kF32 };

/// streams[row * row_stride + s * stream_stride + c], in elements.
struct WideStreams {
  void* data{};
  StreamType type{StreamType::kBF16};
  std::uint32_t streams{}, width{};
  std::size_t row_stride{}, stream_stride{};
  /// Streams packed [row][stream][width].
  static WideStreams Packed(void* data, StreamType type, std::uint32_t streams,
                            std::uint32_t width) {
    return {data, type, streams, width, std::size_t{streams} * width, width};
  }
};

/// The normalized row in the formats its consumers read; any subset. `q8`
/// is the tiled Q8_1 activation layout with its sum sidecar
/// (w8a8/tiled_q8.hpp), `half` FP16 rows row-major or fragment-major.
struct WideReadOutput {
  float* f32{};
  std::size_t f32_stride{};  ///< Elements; zero means `width`.
  void* half{};              ///< FP16 rows of `width`.
  HalfLayout half_layout{HalfLayout::kRowMajor};
  void* q8{};
};

/// Average packed F32 residuals [row][stream][width] into a strided
/// column range of the output. Strides are in elements.
void LaunchStreamMean(const float* residual, float* output, std::size_t rows,
                      std::uint32_t streams, std::uint32_t width,
                      std::size_t output_stride, hipStream_t stream);

/// RMSNorm(sum_s read[s] * S_s) * weight for `rows` rows in one launch.
/// `read` holds `streams` device floats. Requires WideReadShape, plus
/// WideReadQ8 for `q8` and HalfFragmentWidth for fragment-major `half`;
/// throws std::invalid_argument otherwise.
void LaunchWideRead(const WideStreams& streams, const float* read,
                    const float* weight, float eps, std::size_t rows,
                    const WideReadOutput& out, hipStream_t stream);

/// S_s <- S_s * decay[s] + gain[s] * u with u = update (+ extra when
/// non-null), row strides in elements. `decay` and `gain` hold `streams`
/// device floats each. Requires WideWriteShape.
void LaunchWideWrite(const WideStreams& streams, const float* decay,
                     const float* gain, const float* update,
                     std::size_t update_stride, const float* extra,
                     std::size_t extra_stride, std::size_t rows,
                     hipStream_t stream);

}  // namespace gufo::hip::residual
