#pragma once
#include "src/kernels/rocm/ggml/decode.hpp"

namespace gufo::hip::ggml {
struct ColumnBlocks {
  const float* columns;
  unsigned rows, blocks_per_row;
  template<class Encode, class Block>
  __device__ void Write(std::size_t index, Block* output, Encode encode) const {
    const auto row = index / blocks_per_row;
    const auto column = (index % blocks_per_row) * kQ4KBlockSize;
    encode(columns + column * rows + row, rows, output);
  }
};

struct Q8Blocks {
  const void* input;
  template<class Encode, class Block>
  __device__ void Write(std::size_t index, Block* output, Encode encode) const {
    float values[kQ4KBlockSize];
    for (unsigned i = 0; i < kQ4KBlockSize; i += 16) {
      QuantSub16 sub;
      DecodeQuantSub16(core::GgmlType::kQ8_0, input,
                       (index * kQ4KBlockSize + i) / 16, sub);
      for (unsigned j = 0; j < 16; ++j)
        values[i + j] = sub.scale * sub.q[j];
    }
    encode(values, 1, output);
  }
};

template<class Source, class Block, class Encode>
__global__ void Requantize(Source source, Block* output, std::size_t count,
                           Encode encode) {
  const auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count)
    source.Write(index, output + index, encode);
}
}  // namespace gufo::hip::ggml
