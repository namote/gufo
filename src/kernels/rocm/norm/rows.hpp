#pragma once

#include <hip/hip_bfloat16.h>

#include <concepts>
#include <stdexcept>
#include <type_traits>

#include "src/core/hip/detail/hadamard.hpp"
#include "src/kernels/rocm/gemm/half_fragments.hpp"
#include "src/kernels/rocm/norm/rms.hpp"

namespace gufo::hip::norm {

// All strides count elements. Half-width outputs are contiguous (the FP16
// one optionally fragment-major), while grouped weights repeat every
// weight_rows rows.
struct Rows {
  const float *input, *weight;
  float* output;
  _Float16* half;
  hip_bfloat16* bf16;
  const float* residual;
  float* sum;
  std::size_t input_stride, output_stride, width, weight_rows;
  float epsilon;
  bool half_fragments{};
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
    // Issue every load before the first dependent FMA: a load and its FMA in
    // one guarded step serialized the row's loads (Normalize<32> on a
    // 5120-wide row took 11.7 us instead of about 3). Same FMA order.
#pragma unroll
    for (unsigned j = 0; j < Cached; ++j) {
      const auto c = j * 256 + threadIdx.x;
      if (c < width)
        values[j] = read(c);
    }
#pragma unroll
    for (unsigned j = 0; j < Cached; ++j) {
      if (j * 256 + threadIdx.x < width)
        energy = __fmaf_rn(values[j], values[j], energy);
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

// The row values come from Rows::input (plus the optional residual) unless a
// source functor computes element c of row r as source(r, c), e.g. a mix of
// residual streams. A sourced row takes no residual, sum or rotation, and the
// streaming form stages it in LDS so each element is computed once.
struct InputRows {};
template<class Source>
inline constexpr bool kInputRows = std::is_same_v<Source, InputRows>;
// A source that splits an element into its loads (Load: kLoads floats) and
// its arithmetic (Combine). A cached row then issues every load of the row
// before any arithmetic: computed in one step, each element's loads waited
// for the previous element's arithmetic.
template<class Source>
concept GatheredSource = requires(const Source& s, float* raw) {
  { Source::kLoads } -> std::convertible_to<unsigned>;
  s.Load(std::size_t{}, std::size_t{}, raw);
  { s.Combine(raw) } -> std::convertible_to<float>;
};
template<class Source>
constexpr unsigned GatheredLoads() {
  if constexpr (GatheredSource<Source>)
    return Source::kLoads;
  else
    return 1;
}

template<unsigned Cached, bool Q8 = false, bool StoreSum = false,
         bool Plain = false, class Source = InputRows>
__global__ void Normalize(Rows rows, const std::uint32_t* signs, void* packed,
                          Source source) {
  const auto row = blockIdx.x;
  const auto base = row * rows.input_stride;
  const auto width = rows.width;
  const auto* weight = !Plain && rows.weight
                           ? rows.weight + (row % rows.weight_rows) * width
                           : rows.weight;
  extern __shared__ float scratch[];
  __shared__ float waves[8];
  // Gathered loads stay in registers: past 64 a row spills (Normalize<32>
  // over 3 streams: 2 VGPRs, over 4: 36).
  constexpr bool kGathered = Cached && GatheredSource<Source> &&
                             Cached * GatheredLoads<Source>() <= 64;
  float loads[kGathered ? Cached : 1][GatheredLoads<Source>()];
  if constexpr (kGathered) {
#pragma unroll
    for (unsigned j = 0; j < Cached; ++j) {
      const auto c = j * 256 + threadIdx.x;
      if (c < width)
        source.Load(row, c, loads[j]);
    }
  }
  const auto read = [&](std::size_t c) {
    if constexpr (kGathered) {
      // NormalizeValues reads cached element j at column j * 256 + tid.
      return source.Combine(loads[(c - threadIdx.x) / 256]);
    } else if constexpr (!kInputRows<Source>) {
      return source(row, c);
    } else {
      const float input = rows.input[base + c];
      if (!Plain && rows.residual)
        return __fadd_rn(input, rows.residual[base + c]);
      return input;
    }
  };
  const auto store = [&](std::size_t c, float v) {
    if (Plain || rows.output)
      rows.output[row * rows.output_stride + c] = v;
    if (!Plain && rows.half)
      rows.half[rows.half_fragments ? HalfFragmentOffset(row, c, width)
                                    : row * width + c] =
          static_cast<_Float16>(v);
    if (!Plain && rows.bf16)
      rows.bf16[row * width + c] = hip_bfloat16(v);
  };
  float* staged = (!Plain && (Q8 || signs || (!kInputRows<Source> && !Cached)))
                      ? scratch
                      : nullptr;
  // A cached row also loads its weights before the reduction, so their
  // latency overlaps the inputs' instead of following the block sum.
  float cached_weight[Cached ? Cached : 1];
  if constexpr (Cached) {
    if (weight) {
#pragma unroll
      for (unsigned j = 0; j < Cached; ++j) {
        const auto c = j * 256 + threadIdx.x;
        if (c < width)
          cached_weight[j] = weight[c];
      }
    }
  }
  NormalizeValues<Cached, false>(
      width, rows.epsilon, staged, waves, read,
      [&](std::size_t c, float raw, float unit) {
        if (!Plain && rows.sum)
          rows.sum[base + c] = raw;
        // NormalizeValues stores cached element j at column j * 256 + tid.
        float scale = 1.F;
        if (weight)
          scale = Cached ? cached_weight[(c - threadIdx.x) / 256] : weight[c];
        const float v = weight ? __fmul_rn(unit, scale) : unit;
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
  if (staged) {
    if constexpr (Q8)
      __syncthreads();
    for (std::size_t c = threadIdx.x; c < width; c += blockDim.x) {
      store(c, scratch[c]);
      if constexpr (Q8) {
        const auto sample = QuantizeQ8WaveLane<!StoreSum>(scratch[c]);
        const auto groups = rows.weight_rows;
        StoreQ8ActLane<StoreSum>(packed, gridDim.x / groups,
                                 groups * width / 32, row / groups,
                                 ((row % groups) * width + c) / 32, c % 32,
                                 sample.scale, sample.code);
      }
    }
  }
}

template<bool StoreSum = false, class Source = InputRows>
inline void RmsRows(const float* x, std::size_t ldx, const float* weight,
                    float* out, std::size_t ldo, std::size_t dim,
                    std::size_t rows, float eps, hipStream_t stream,
                    _Float16* half = nullptr, hip_bfloat16* bf16 = nullptr,
                    std::size_t groups = 1,
                    const std::uint32_t* signs = nullptr,
                    const float* residual = nullptr, float* sum = nullptr,
                    void* packed = nullptr,
                    HalfLayout half_layout = HalfLayout::kRowMajor,
                    Source source = {}) {
  if constexpr (!kInputRows<Source>)
    if (signs || residual || sum)
      throw std::invalid_argument(
          "a sourced norm row takes no rotation, "
          "residual or sum");
  if (!rows || !dim)
    return;
  Rows args{x,
            weight,
            out,
            half,
            bf16,
            residual,
            sum,
            ldx,
            ldo,
            dim,
            groups,
            eps,
            half_layout == HalfLayout::kFragments};
  const auto lds =
      signs || packed || !kInputRows<Source> ? dim * sizeof(float) : 0;
  if (packed) {
    Normalize<0, true, StoreSum, false, Source>
        <<<rows, 256, lds, stream>>>(args, signs, packed, source);
    LaunchZeroQ8ActTail<StoreSum>(packed, rows / groups, dim * groups, stream);
    return;
  }
  // Small batches can keep each thread's complete slice across the reduction.
  // Larger batches and widths use the streaming loop.
  const auto launch = [&]<unsigned Cached>() {
    if (out && !half && !bf16 && !signs && !residual && !sum && groups == 1 &&
        kInputRows<Source>)
      Normalize<Cached, false, false, true>
          <<<rows, 256, 0, stream>>>(args, nullptr, nullptr, InputRows{});
    else
      // A register-held sourced row needs no staging.
      Normalize<Cached, false, false, false, Source>
          <<<rows, 256, kInputRows<Source> || !Cached ? lds : 0, stream>>>(
              args, signs, nullptr, source);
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

}  // namespace gufo::hip::norm
