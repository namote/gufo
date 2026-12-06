#pragma once

#include "src/kernels/rocm/attention/per_query.hpp"
#include "src/kernels/rocm/gemm/tiled.hpp"

namespace gufo::hip::attention {

// One query tile spans 16 queries with individual key bounds and one KV head.
// Wide BF16 tiles divide both contractions across four waves so a lane holds
// only its quarter of Q and the value accumulators.
// Scores stay in F32. The operand and PV precision follow the launch policy.
template<unsigned Width, bool BF16 = false, bool FloatValues = false, class Map>
__global__ __launch_bounds__(128) void WmmaRows(Map map, unsigned rows) {
  static_assert(Width % 16 == 0);
  constexpr bool cooperative = BF16 && Width % 64 == 0;
  constexpr unsigned fragments = Width / (cooperative ? 64 : 16);
  const auto operand = [](auto value) {
    return __builtin_bit_cast(_Float16, gemm::MatrixBits<BF16>(value));
  };
  const unsigned lane = threadIdx.x % 32, index = lane % 16, half = lane / 16;
  const unsigned wave = threadIdx.x / 32;
  const unsigned base = (cooperative ? blockIdx.x : blockIdx.x * 4 + wave) * 16;
  const unsigned channel = cooperative ? wave * (Width / 4) : 0;
  if (base >= rows)
    return;
  const unsigned head = blockIdx.y;
  auto row = map(min(base + index, rows - 1), head, 0);
  const int first = row.Begin(), last = row.End();
  int start = first, end = last;
#pragma unroll
  for (int d = 8; d; d /= 2) {
    start = min(start, __shfl_xor(start, d, 16));
    end = max(end, __shfl_xor(end, d, 16));
  }
  constexpr bool staged_query = cooperative && Width >= 512;
  __shared__ volatile gemm::HalfFragment
      cached_q[staged_query ? 4 * fragments : 1][16];
  gemm::HalfFragment q[staged_query ? 1 : fragments];
  gemm::Fragment output[fragments]{};
#pragma unroll
  for (unsigned f = 0; f < fragments; ++f) {
    gemm::HalfFragment fragment;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j)
      fragment[j] = operand(row.Query(channel + f * 16 + j));
    if constexpr (staged_query) {
      if (!half)
        cached_q[wave * fragments + f][index] = fragment;
    } else
      q[f] = fragment;
  }
  if constexpr (staged_query)
    __syncthreads();
  float maximum = row.Sink();
  float denominator = maximum == -INFINITY ? 0.F : 1.F;
  __shared__ volatile float tile[4][16][16];
  __shared__ volatile float shared_scores[cooperative ? 4 : 1]
                                         [cooperative ? 16 : 1]
                                         [cooperative ? 16 : 1];
  constexpr unsigned score_unroll = cooperative ? 1 : 16;
  for (int k = start; k < end; k += 16) {
    gemm::Fragment dots{};
#pragma unroll
    for (unsigned f = 0; f < fragments; ++f) {
      gemm::HalfFragment keys;
#pragma unroll
      for (unsigned j = 0; j < 16; ++j)
        keys[j] = k + int(index) < end
                      ? operand(row.Key(k + index, channel + f * 16 + j))
                      : _Float16(0);
      if constexpr (staged_query)
        dots = gemm::Accumulate<BF16>(cached_q[wave * fragments + f][index],
                                      keys, dots);
      else
        dots = gemm::Accumulate<BF16>(q[f], keys, dots);
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      tile[wave][2 * i + half][index] = dots[i];
    if constexpr (cooperative)
      __syncthreads();
    else
      __builtin_amdgcn_wave_barrier();
    float local_scores[cooperative ? 1 : 16];
    const auto read_score = [&](unsigned j) {
      if constexpr (cooperative)
        return float(shared_scores[wave][index][j]);
      else
        return local_scores[j];
    };
    const auto store_score = [&](unsigned j, float score) {
      if constexpr (cooperative) {
        if (!half)
          shared_scores[wave][index][j] = score;
      } else
        local_scores[j] = score;
    };
    float next = maximum;
    // Keep the score tile in LDS through the max and exponential passes.
    // Evaluating one key at a time bounds live registers in precise expf.
#pragma unroll score_unroll
    for (unsigned j = 0; j < 16; ++j) {
      const int pos = k + j;
      float dot;
      if constexpr (cooperative) {
        dot = (tile[0][index][j] + tile[1][index][j]) +
              (tile[2][index][j] + tile[3][index][j]);
      } else {
        dot = tile[wave][index][j];
      }
      const float value =
          pos >= first && pos < last ? row.Score(dot, pos) : -INFINITY;
      store_score(j, value);
      next = fmaxf(next, value);
    }
    if constexpr (cooperative)
      __syncthreads();
    else
      __builtin_amdgcn_wave_barrier();
    const float correction = SoftmaxScale(maximum, next);
    denominator *= correction;
    maximum = next;
#pragma unroll score_unroll
    for (unsigned j = 0; j < 16; ++j) {
      const float p = SoftmaxScale(read_score(j), next);
      store_score(j, p);
      if constexpr (requires { decltype(row)::kRoundProbSum; }) {
        static_assert(BF16 && decltype(row)::kRoundProbSum);
        denominator += float(hip_bfloat16(p));
      } else
        denominator += p;
    }
    __builtin_amdgcn_wave_barrier();
    static_assert(!FloatValues || cooperative);
    gemm::HalfFragment probabilities;
    if constexpr (!FloatValues) {
#pragma unroll
      for (unsigned j = 0; j < 16; ++j)
        probabilities[j] = operand(read_score(j));
    }
#pragma unroll
    for (unsigned f = 0; f < fragments; ++f) {
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        output[f][i] *= __shfl(correction, 2 * i + half, 32);
      if constexpr (FloatValues) {
#pragma clang loop unroll(disable)
        for (unsigned j = 0; j < 16; ++j) {
          const float value =
              k + int(j) < end
                  ? float(row.Value(k + j, channel + 16 * f + index))
                  : 0.F;
#pragma unroll
          for (unsigned i = 0; i < 8; ++i)
            output[f][i] =
                fmaf(shared_scores[wave][2 * i + half][j], value, output[f][i]);
        }
      } else {
        gemm::HalfFragment v;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j)
          v[j] = k + int(j) < end
                     ? operand(row.Value(k + j, channel + f * 16 + index))
                     : _Float16(0);
        output[f] = gemm::Accumulate<BF16>(probabilities, v, output[f]);
      }
    }
  }
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned qindex = 2 * i + half;
    const unsigned token = base + qindex;
    const float z = __shfl(denominator, qindex, 32);
    const float m = __shfl(maximum, qindex, 32);
    if (token < rows) {
      auto destination = map(token, head, 0);
#pragma unroll
      for (unsigned f = 0; f < fragments; ++f)
        destination.Store(channel + f * 16 + index, output[f][i], m, z);
    }
  }
}

template<unsigned Width, bool BF16 = false, bool FloatValues = false, class Map>
void LaunchWmmaRows(Map map, unsigned rows, unsigned heads,
                    hipStream_t stream) {
  constexpr unsigned rows_per_block = BF16 && Width % 64 == 0 ? 16 : 64;
  if (rows && heads)
    WmmaRows<Width, BF16, FloatValues>
        <<<dim3((rows + rows_per_block - 1) / rows_per_block, heads), 128, 0,
           stream>>>(map, rows);
}

}  // namespace gufo::hip::attention
