#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "src/kernels/rocm/w8a8/direct_gemm_kernel.hpp"

namespace gufo::hip {
namespace {
template<std::uint32_t WavesPerBlock, std::size_t TokensPerWave, class Input>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q8KBlockGemmKernel(const void* __restrict__ w,
                            const Input* __restrict__ x, float* __restrict__ y,
                            std::size_t batch, std::size_t m, std::size_t k) {
  const std::size_t lane = threadIdx.x & 31u;
  const std::size_t warp_id = threadIdx.x >> 5u;
  const std::size_t row = (blockIdx.x * WavesPerBlock) + warp_id;
  if (row >= m) {
    return;
  }

  const std::size_t first =
      static_cast<std::size_t>(blockIdx.y) * TokensPerWave;
  x += first * k;
  y += first * m;
  batch -= first;
  const std::size_t num_blocks = k / kQ8KBlockSize;
  const auto* row_blocks = static_cast<const Q8KBlock*>(w) + (row * num_blocks);
  float sums[TokensPerWave] = {};

  for (std::size_t block = 0; block < num_blocks; ++block) {
#pragma unroll
    for (std::size_t token = 0; token < TokensPerWave; ++token) {
      if (token < batch)
        sums[token] += Q8KBlockPartial(
            row_blocks[block], x + token * k + block * kQ8KBlockSize, lane);
    }
  }

#pragma unroll
  for (std::size_t token = 0; token < TokensPerWave; ++token) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      sums[token] += __shfl_xor(sums[token], offset);
    }
  }

  if (lane == 0) {
#pragma unroll
    for (std::size_t token = 0; token < TokensPerWave; ++token) {
      if (token < batch) {
        y[(token * m) + row] = sums[token];
      }
    }
  }
}

void CheckQ8BlockShape(std::size_t m, std::size_t k, std::size_t ldx,
                       std::size_t ldy) {
  if (k % kQ8_0BlockSize || ldx < k || ldy < m)
    throw std::invalid_argument(
        "Q8_0 projection requires complete K32 blocks and valid row strides");
}

// Decoding a single token streams weight rows without staging a token tile.
template<bool Indexed, class Input>
__global__ void Q8BlockGemvKernel(const void* weights, const Input* x, float* y,
                                  std::size_t m, std::size_t k, std::size_t ldx,
                                  std::size_t ldy, int gather_div = 0,
                                  const int* sorted = nullptr,
                                  const int* offsets = nullptr,
                                  const float* expert_scale = nullptr) {
  const auto expert = blockIdx.y, lane = threadIdx.x % 32;
  const std::size_t row =
      std::size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= m)
    return;
  const auto weight_row = static_cast<std::size_t>(expert) * m + row;
  const float scale = Indexed && expert_scale ? expert_scale[expert] : 1.0F;
  const int begin = Indexed ? offsets[expert] : 0;
  const int end = Indexed ? offsets[expert + 1] : 1;
  for (int i = begin; i < end; ++i) {
    const auto pair = Indexed ? static_cast<std::size_t>(sorted[i]) : 0;
    const auto* input = x + (gather_div ? pair / gather_div : pair) * ldx;
    const float value = Q8BlockLaneDot(weights, weight_row, input, k, lane);
    if (lane == 0)
      y[pair * ldy + row] = value * scale;
  }
}

// Stage each activation vector once for the block's output rows. Ragged token
// tiles predicate their last few reads and stores; no padding allocation.
template<class Input, bool Strided>
void LaunchTiles(const void* w, const Input* x, float* y, std::size_t batch,
                 std::size_t m, std::size_t k, std::size_t ldx, std::size_t ldy,
                 hipStream_t stream) {
  const auto launch = [&]<unsigned Width, unsigned Waves, unsigned Rows>() {
    dim3 grid((m + Waves * Rows - 1) / (Waves * Rows),
              (batch + Width - 1) / Width);
    SmallBatchQ8_0ExactFp32VecGEMMKernel<Waves, Width, Rows, false, false, 32,
                                         1, Width, false, true, Input, Strided>
        <<<grid, Waves * 32, 0, stream>>>(w, x, y, m, k, batch, ldx, ldy);
  };
  if (batch == 1)
    Q8BlockGemvKernel<false>
        <<<(m + 7) / 8, 256, 0, stream>>>(w, x, y, m, k, ldx, ldy);
  else if (m <= 96)
    launch.template operator()<1, 8, 1>();
  else if (batch == 2)
    launch.template operator()<2, 16, 2>();
  else if (batch <= 4)
    launch.template operator()<4, 16, 2>();
  else if (batch == 7 && k / m >= 3)
    launch.template operator()<7, 32, 2>();
  else
    launch.template operator()<8, 16, 3>();
}
}  // namespace

void LaunchIndexedQ8BlockGemm(const void* weights, const float* x, float* y,
                              int experts, int m, int k, int ldx, int ldy,
                              int gather_div, const int* sorted,
                              const int* offsets, const float* expert_scale,
                              hipStream_t stream) {
  if (m <= 0 || k <= 0 || experts <= 0)
    return;
  CheckQ8BlockShape(m, k, ldx, ldy);
  Q8BlockGemvKernel<true><<<dim3((m + 7) / 8, experts), 256, 0, stream>>>(
      weights, x, y, m, k, ldx, ldy, gather_div, sorted, offsets, expert_scale);
}

template<class Input>
void LaunchQ8KGemm(const void* w, const Input* x, float* y, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream) {
  if (!m || !k || !batch)
    return;
  if (k % kQ8KBlockSize)
    throw std::invalid_argument(
        "Q8_K projection requires complete K256 blocks");
  const auto launch = [&]<unsigned Width>() {
    Q8KBlockGemmKernel<8, Width>
        <<<dim3((m + 7) / 8, (batch + Width - 1) / Width), 256, 0, stream>>>(
            w, x, y, batch, m, k);
  };
  if (batch == 1)
    launch.template operator()<1>();
  else if (batch == 2)
    launch.template operator()<2>();
  else if (batch <= 4)
    launch.template operator()<4>();
  else
    launch.template operator()<8>();
}
template void LaunchQ8KGemm(const void*, const float*, float*, std::size_t,
                            std::size_t, std::size_t, hipStream_t);
template void LaunchQ8KGemm(const void*, const hip_bfloat16*, float*,
                            std::size_t, std::size_t, std::size_t, hipStream_t);

void LaunchQ8BlockGemm(const void* w, const float* x, float* y,
                       std::size_t batch, std::size_t m, std::size_t k,
                       std::size_t ldx, std::size_t ldy, hipStream_t stream) {
  if (!m || !k || !batch)
    return;
  CheckQ8BlockShape(m, k, ldx, ldy);
  if (ldx != k || ldy != m ||
      reinterpret_cast<std::uintptr_t>(x) % alignof(float4)) {
    LaunchTiles<float, true>(w, x, y, batch, m, k, ldx, ldy, stream);
    return;
  }
  // Wave64 can reuse a projection across groups of sixteen or several short
  // verification tiles in one block. Both launch choices preserve FP32 input.
  while (batch) {
    if (detail::TryLaunchQ8SmallBatchWave64(w, x, y, batch, m, k, stream))
      return;
    const std::size_t groups = std::min<std::size_t>(4, batch / 16);
    if (!groups || !detail::TryLaunchQ8SmallBatchWave64(w, x, y, 16, m, k,
                                                        stream, groups)) {
      LaunchTiles<float, false>(w, x, y, batch, m, k, ldx, ldy, stream);
      return;
    }
    batch -= groups * 16;
    x += groups * 16 * k;
    y += groups * 16 * m;
  }
}

void LaunchQ8BlockGemm(const void* w, const hip_bfloat16* x, float* y,
                       std::size_t batch, std::size_t m, std::size_t k,
                       std::size_t ldx, std::size_t ldy, hipStream_t stream) {
  if (!m || !k || !batch)
    return;
  CheckQ8BlockShape(m, k, ldx, ldy);
  LaunchTiles<hip_bfloat16, true>(w, x, y, batch, m, k, ldx, ldy, stream);
}
}  // namespace gufo::hip
