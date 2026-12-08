#pragma once

#include <hip/hip_fp16.h>

#include "src/core/quant/exl3/prefill_gemm.hpp"
#include "src/core/quant/exl3/trellis.hpp"

namespace gufo::hip::exl3 {
// Bind this tile to its grouped projection or expert bucket. Inactive tiles
// exit before touching the operands. A malformed expert poisons its own rows.
template<int Batching, int TrellisBits, int BM, int BN, int kThreads>
__device__ __forceinline__ bool BindWmmaOperand(
    const void* __restrict__& w, const short* __restrict__& x,
    float* __restrict__& y, const float* __restrict__& gate, const void* up,
    const std::int32_t* __restrict__& row_exponents, int& batch,
    int& trellis_rows, int m, int k, int t_block, int r_block, int tid) {
  if constexpr (Batching == 1) {
    if (!up)
      return true;
    const auto& problem = static_cast<const Exl3GemmProblem*>(up)[blockIdx.z];
    if constexpr (TrellisBits > 0)
      w = problem.trellis;
    x = static_cast<const short*>(problem.x);
    y = problem.y;
    gate = reinterpret_cast<const float*>(problem.svh);
    batch = static_cast<int>(problem.rows);
    trellis_rows = problem.trellis_rows ? problem.trellis_rows : m;
    if (t_block >= batch)
      return false;
  } else if constexpr (Batching == 2 || Batching == 3) {
    // Batching 3: the same buckets with FP16 output rows (y holds halves),
    // each row first divided by 2^row_exponents[row] when that is positive.
    if (blockIdx.z >= *reinterpret_cast<const std::uint32_t*>(gate))
      return false;
    const Exl3PrefillBucket bucket =
        static_cast<const Exl3PrefillBucket*>(up)[blockIdx.z];
    batch = static_cast<int>(bucket.count);
    // Bucket classes (Exl3BuildExpertBuckets): a hot expert's rows come in
    // buckets of BN/2 < count <= BN for a token tile wider than 64; the
    // 64-token tile takes the rest. Each bucket has exactly one taker.
    if (t_block >= batch || batch > BN || (BN > 64 && batch <= BN / 2))
      return false;
    const auto& linear =
        static_cast<const quant::exl3::DeviceLinear*>(w)[bucket.expert];
    x += static_cast<std::size_t>(bucket.first) * k;
    if constexpr (Batching == 3) {
      y = reinterpret_cast<float*>(reinterpret_cast<__half*>(y) +
                                   static_cast<std::size_t>(bucket.first) * m);
      if (row_exponents != nullptr)
        row_exponents += bucket.first;
    } else {
      y += static_cast<std::size_t>(bucket.first) * m;
    }
    if (linear.codebook != exl3::CodeCodebookEnum(TrellisBits) ||
        exl3::RateCode(linear.rate.bits, linear.rate.half) !=
            exl3::CodeRate(TrellisBits) ||
        linear.k != unsigned(k) || linear.n != unsigned(m)) {
      // Contract violation: poison this bucket's block of outputs.
      for (int i = tid; i < BM * BN; i += kThreads) {
        const int token = t_block + i / BM, row = r_block + i % BM;
        if (token < batch && row < m) {
          if constexpr (Batching == 3)
            reinterpret_cast<__half*>(
                y)[static_cast<std::size_t>(token) * m + row] =
                __float2half(__builtin_nanf(""));
          else
            y[static_cast<std::size_t>(token) * m + row] = __builtin_nanf("");
        }
      }
      return false;
    }
    w = linear.trellis;
  }
  return true;
}
}  // namespace gufo::hip::exl3
