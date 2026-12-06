#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/moe/nv_weight.hpp"

namespace gufo::hip::embedding {

// Packed weights decode one native 16-value strip per thread, so all the
// channels sharing a scale use a single decode. Dense inputs copy one value.
template<bool Packed, class Id, class Out>
__global__ void LookupKernel(const void* table, core::GgmlType type,
                             const Id* ids, unsigned scalar_id, Out* output,
                             std::size_t dim, std::size_t stride,
                             unsigned streams, float scale,
                             hip_bfloat16* narrow) {
  constexpr unsigned channels = Packed ? 16 : 1;
  const auto items = dim / channels;
  const auto chunks = (items + blockDim.x - 1) / blockDim.x;
  const auto token = blockIdx.x / chunks;
  const std::size_t row = ids ? static_cast<unsigned>(ids[token]) : scalar_id;
  const auto item = (blockIdx.x % chunks) * blockDim.x + threadIdx.x;
  if (item >= items)
    return;
  float values[channels];
  if constexpr (Packed) {
    if (static_cast<unsigned>(type) == moe::NvWeight::gguf_type) {
      moe::NvWeight{}.Read(table, row, item, dim, values);
    } else {
      const auto* data = static_cast<const std::uint8_t*>(table) +
                         row * QuantRowBytes(type, dim);
      QuantSub16 sub;
      DecodeQuantSub16(type, data, item, sub);
#pragma unroll
      for (unsigned i = 0; i < channels; ++i)
        values[i] = sub.scale * static_cast<float>(sub.q[i]) - sub.offset;
    }
  } else {
    const auto offset = row * dim + item;
    if (type == core::GgmlType::kF32)
      values[0] = static_cast<const float*>(table)[offset];
    else if (type == core::GgmlType::kBF16)
      values[0] = float(static_cast<const hip_bfloat16*>(table)[offset]);
    else
      values[0] = __half2float(static_cast<const __half*>(table)[offset]);
  }
  for (unsigned s = 0; s < streams; ++s) {
    auto* dst = output + token * stride + s * dim + item * channels;
#pragma unroll
    for (unsigned i = 0; i < channels; ++i) {
      const float v = values[i] * scale;
      if (narrow) {
        const hip_bfloat16 b(v);
        narrow[token * stride + s * dim + item * channels + i] = b;
        dst[i] = static_cast<Out>(float(b));
      } else
        dst[i] = static_cast<Out>(v);
    }
  }
}

template<class Id, class Out>
void Lookup(const void* table, core::GgmlType type, const Id* ids,
            unsigned scalar_id, Out* output, std::size_t dim, std::size_t rows,
            std::size_t stride, unsigned streams, hipStream_t stream,
            float scale = 1.F, hip_bfloat16* narrow = nullptr) {
  if (!rows || !dim)
    return;
  const auto launch = [&]<bool Packed>() {
    const auto items = dim / (Packed ? 16 : 1);
    LookupKernel<Packed><<<rows*((items + 255) / 256), 256, 0, stream>>>(
        table, type, ids, scalar_id, output, dim, stride, streams, scale,
        narrow);
  };
  if (type == core::GgmlType::kF32 || type == core::GgmlType::kBF16 ||
      type == core::GgmlType::kF16)
    launch.template operator()<false>();
  else
    launch.template operator()<true>();
}
}  // namespace gufo::hip::embedding
