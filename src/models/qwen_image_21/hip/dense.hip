#include "src/kernels/rocm/activation/rounded.hpp"
#include "src/kernels/rocm/gemm/packed_projection.hpp"
#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"

namespace gufo::models::qwen_image_21::hip {
namespace matrix = ::gufo::hip::gemm;

bool DenseShape(int channels, int inner) {
  return channels > 0 && inner > 0 && inner % 16 == 0;
}

void PackDense16(const uint16_t* input, uint16_t* output, int rows, int cols,
                 hipStream_t stream) {
  matrix::PackRows16(input, output, rows, cols, stream);
}
bool DenseBf16(const uint16_t* weights, const uint16_t* input, uint16_t* output,
               int rows, int channels, int inner, hipStream_t stream) {
  if (rows < 1 || !weights || !input || !output || !DenseShape(channels, inner))
    return false;
  struct Store {
    uint16_t* out;
    int channels;
    __device__ void Finish(unsigned token, unsigned channel,
                           const float (&value)[1]) const {
      out[size_t(token) * channels + channel] = Bf16(value[0]).data;
    }
  };
  matrix::ProjectPacked<1>(input, {weights}, Store{output, channels}, rows,
                           channels, inner, stream);
  return true;
}
bool DenseSwiGlu(const uint16_t* gate, const uint16_t* up,
                 const uint16_t* input, uint16_t* output, int rows,
                 int channels, int inner, hipStream_t stream) {
  if (rows < 1 || !gate || !up || !input || !output ||
      !DenseShape(channels, inner) || channels % 16)
    return false;
  struct Store {
    uint16_t* out;
    int rows;
    __device__ void Finish(unsigned token, unsigned channel,
                           const float (&value)[2]) const {
      out[(size_t(channel / 16) * rows + token) * 16 + channel % 16] =
          Bf16(::gufo::hip::activation::RoundedSwiGluValue<true>(value[0],
                                                                 value[1]))
              .data;
    }
  };
  matrix::ProjectPacked<2>(input, {gate, up}, Store{output, rows}, rows,
                           channels, inner, stream);
  return true;
}
}  // namespace gufo::models::qwen_image_21::hip
