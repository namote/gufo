#pragma once

#include <hip/hip_bfloat16.h>

#include "src/core/hip/detail/hadamard.hpp"
#include "src/kernels/rocm/norm/rms.hpp"

namespace gufo::hip::norm {

// All strides count elements. Half-width outputs are contiguous, while
// grouped weights repeat every weight_rows rows.
struct Rows {
  const float *input, *weight;
  float* output;
  _Float16* half;
  hip_bfloat16* bf16;
  const float* residual;
  float* sum;
  std::size_t input_stride, output_stride, width, weight_rows;
  float epsilon;
};

// Keep short rows in registers. With staged supplied the streaming variant
// retains each input in LDS instead; very wide unrotated rows reread it.
template<unsigned Cached = 0, bool Reused = true, class Read, class Store>
__device__ void NormalizeValues(std::size_t width, float eps, float* staged,
                                float* waves, Read read, Store store,
                                float l2_floor = -1.F) {
  float values[Cached ? Cached : 1];
  float energy = 0;
  if constexpr (Cached) {
#pragma unroll
    for (unsigned j = 0; j < Cached; ++j) {
      const auto c = j * 256 + threadIdx.x;
      if (c < width) {
        values[j] = read(c);
        energy = __fmaf_rn(values[j], values[j], energy);
      }
    }
  } else {
    for (std::size_t c = threadIdx.x; c < width; c += blockDim.x) {
      const float v = read(c);
      if (staged)
        staged[c] = v;
      energy = __fmaf_rn(v, v, energy);
    }
  }
  const float total = attention::BlockSum<Reused>(energy, waves);
  float inv;
  if (l2_floor >= 0.F) {
    const float magnitude = fmaxf(sqrtf(total), l2_floor);
    inv = magnitude > 0.F ? 1.F / magnitude : 0.F;
  } else {
    inv = ScaleFromEnergy(total, width, eps);
  }
  if constexpr (Cached) {
#pragma unroll
    for (unsigned j = 0; j < Cached; ++j) {
      const auto c = j * 256 + threadIdx.x;
      if (c < width)
        store(c, values[j], __fmul_rn(values[j], inv));
    }
  } else {
    for (std::size_t c = threadIdx.x; c < width; c += blockDim.x) {
      const float v = staged ? staged[c] : read(c);
      store(c, v, __fmul_rn(v, inv));
    }
  }
}

template<unsigned Cached, bool Q8 = false, bool StoreSum = false,
         bool Plain = false>
__global__ void Normalize(Rows rows, const std::uint32_t* signs, void* packed) {
  const auto row = blockIdx.x;
  const auto base = row * rows.input_stride;
  const auto width = rows.width;
  const auto* weight = !Plain && rows.weight
                           ? rows.weight + (row % rows.weight_rows) * width
                           : rows.weight;
  extern __shared__ float scratch[];
  __shared__ float waves[8];
  const auto read = [&](std::size_t c) {
    const float input = rows.input[base + c];
    if (!Plain && rows.residual)
      return __fadd_rn(input, rows.residual[base + c]);
    return input;
  };
  const auto store = [&](std::size_t c, float v) {
    if (Plain || rows.output)
      rows.output[row * rows.output_stride + c] = v;
    if (!Plain && rows.half)
      rows.half[row * width + c] = static_cast<_Float16>(v);
    if (!Plain && rows.bf16)
      rows.bf16[row * width + c] = hip_bfloat16(v);
  };
  float* staged = (!Plain && (Q8 || signs)) ? scratch : nullptr;
  NormalizeValues<Cached, false>(
      width, rows.epsilon, staged, waves, read,
      [&](std::size_t c, float raw, float unit) {
        if (!Plain && rows.sum)
          rows.sum[base + c] = raw;
        const float v = weight ? __fmul_rn(unit, weight[c]) : unit;
        if (staged)
          staged[c] = v;
        else
          store(c, v);
      });
  if (!Plain && signs) {
    __syncthreads();
    hadamard::RotateRowSegments<32>(scratch, width, signs, threadIdx.x,
                                    blockDim.x);
    __syncthreads();
  }
  if constexpr (Q8) {
    __syncthreads();
    for (std::size_t c = threadIdx.x; c < width; c += blockDim.x) {
      const auto sample = QuantizeQ8WaveLane(scratch[c]);
      StoreQ8ActLane<StoreSum>(packed, gridDim.x, width / 32, row, c / 32,
                               c % 32, sample.scale, sample.code);
    }
  } else if (!Plain && signs) {
    for (std::size_t c = threadIdx.x; c < width; c += blockDim.x)
      store(c, scratch[c]);
  }
}

inline void RmsRows(const float* x, std::size_t ldx, const float* weight,
                    float* out, std::size_t ldo, std::size_t dim,
                    std::size_t rows, float eps, hipStream_t stream,
                    _Float16* half = nullptr, hip_bfloat16* bf16 = nullptr,
                    std::size_t groups = 1,
                    const std::uint32_t* signs = nullptr,
                    const float* residual = nullptr, float* sum = nullptr) {
  if (!rows || !dim)
    return;
  Rows args{x,   weight, out, half, bf16,   residual,
            sum, ldx,    ldo, dim,  groups, eps};
  const auto lds = signs ? dim * sizeof(float) : 0;
  // Small batches can keep each thread's complete slice across the reduction.
  // Larger batches and widths use the streaming loop.
  const auto launch = [&]<unsigned Cached>() {
    if (out && !half && !bf16 && !signs && !residual && !sum && groups == 1)
      Normalize<Cached, false, false, true>
          <<<rows, 256, 0, stream>>>(args, nullptr, nullptr);
    else
      Normalize<Cached><<<rows, 256, lds, stream>>>(args, signs, nullptr);
  };
  const auto items = (dim + 255) / 256;
  if (items == 1)
    launch.template operator()<1>();
  else if (rows <= 64 && items <= 16)
    launch.template operator()<16>();
  else if (rows <= 64 && items <= 32)
    launch.template operator()<32>();
  else
    launch.template operator()<0>();
}

template<bool StoreSum>
void RmsRowsQ8(const float* x, const float* residual, const float* weight,
               float* sum, void* packed, std::size_t rows, std::size_t dim,
               float eps, const std::uint32_t* signs, hipStream_t stream) {
  if (!rows || !dim)
    return;
  Rows args{x,
            weight,
            nullptr,
            nullptr,
            nullptr,
            residual,
            residual ? sum : nullptr,
            dim,
            dim,
            dim,
            1,
            eps};
  Normalize<0, true, StoreSum>
      <<<rows, 256, dim * sizeof(float), stream>>>(args, signs, packed);
  LaunchZeroQ8ActTail<StoreSum>(packed, rows, dim, stream);
}
}  // namespace gufo::hip::norm
