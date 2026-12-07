#pragma once
#include <hip/hip_fp16.h>

#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::w8a8 {
struct Q8_1Block {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_1Block) == 36);

/// Keeps fast-math from folding a stored value's arithmetic into what
/// follows: the quantization must see exactly the float that was stored.
__device__ __forceinline__ float Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

/// Write a K32 block with F16 scale and sum. Mirror indices use the same lane.
__device__ __forceinline__ void QuantizeQ8_1Lane(float v, void* y,
                                                 std::size_t i,
                                                 void* mirror = nullptr,
                                                 std::size_t j = 0) {
  const float xi = Materialize(v);
  float amax = fabsf(xi);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, XorLane(amax, offset));
  }
  const float d = amax / 127.0f;
  // A subnormal F32 step can round down far enough that peak / d exceeds 127.
  const std::int8_t q =
      d == 0.0f ? 0 : fminf(127.0f, fmaxf(-127.0f, roundf(xi / d)));
  // The block sum is d*sum(q), as in quantize_q8_1. The steps are spelled
  // out: after the divergent `q`, a `#pragma unroll` loop stays rolled and
  // dispatches XorLane's switch at run time, doubling HcCombineKernel.
  int sumq = q;
  sumq += XorLane(sumq, 16);
  sumq += XorLane(sumq, 8);
  sumq += XorLane(sumq, 4);
  sumq += XorLane(sumq, 2);
  sumq += XorLane(sumq, 1);
  const auto store = [&](void* dest, std::size_t index) {
    auto& block = static_cast<Q8_1Block*>(dest)[index / 32];
    block.qs[index % 32] = q;
    if (index % 32 == 0)
      block.ds = make_half2(d, d * sumq);
  };
  store(y, i);
  if (mirror)
    store(mirror, j);
}

// Four-dimensional input view in elements; output rows are packed and padded.
struct RowView {
  std::size_t columns, padded, rows, planes;
  std::size_t row_stride, plane_stride, batch_stride;
};

template<bool SortSlots>
__global__ void PackQ8Rows(const float* x, void* output, RowView view,
                           const int32_t* ids, int32_t* experts,
                           int32_t* slots) {
  const std::size_t column = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (column >= view.padded)
    return;
  const unsigned row = blockIdx.y;
  const std::size_t group = blockIdx.z;
  std::size_t dest = group * view.rows + row;
  if constexpr (SortSlots) {
    const int id = ids[row];
    unsigned rank = 0;
    for (unsigned other = threadIdx.x % 32; other < view.rows; other += 32)
      rank += ids[other] < id || (ids[other] == id && other < row);
    for (int shift = 16; shift; shift /= 2)
      rank += XorLane(rank, shift);
    dest = rank;
    if (!column) {
      experts[rank] = id;
      slots[rank] = row;
    }
  }
  const auto base = row * view.row_stride +
                    (group % view.planes) * view.plane_stride +
                    (group / view.planes) * view.batch_stride;
  QuantizeQ8_1Lane(column < view.columns ? x[base + column] : 0.0F, output,
                   dest * view.padded + column);
}

}  // namespace gufo::hip::w8a8
