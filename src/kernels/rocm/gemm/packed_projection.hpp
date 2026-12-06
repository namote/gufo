#pragma once
#include <array>
#include <stdexcept>

#include "src/kernels/rocm/gemm/tiled.hpp"

namespace gufo::hip::gemm {
template<bool Pack>
__global__ void PermuteK16(const std::uint16_t* input, std::uint16_t* output,
                           int rows, int cols) {
  __shared__ __align__(16) std::uint16_t tile[64][72];
  const int tid = threadIdx.x, first_row = blockIdx.y * 64;
  const int first_col = blockIdx.x * 64;
  const int row = tid / 4, col = (tid % 4) * 16;
  uint4 a{}, b{};
  if (first_row + row < rows && first_col + col < cols) {
    const auto source =
        input + (Pack ? std::size_t(first_row + row) * cols + first_col + col
                      : std::size_t((first_col + col) / 16) * rows * 16 +
                            (first_row + row) * 16);
    a = *reinterpret_cast<const uint4*>(source);
    b = *reinterpret_cast<const uint4*>(source + 8);
  }
  *reinterpret_cast<uint4*>(&tile[row][col]) = a;
  *reinterpret_cast<uint4*>(&tile[row][col + 8]) = b;
  __syncthreads();
  const int part = tid / 64, dest_row = tid % 64;
  if (first_row + dest_row < rows && first_col + part * 16 < cols) {
    auto dest =
        output + (Pack ? std::size_t(first_col / 16 + part) * rows * 16 +
                             (first_row + dest_row) * 16
                       : std::size_t(first_row + dest_row) * cols + first_col +
                             part * 16);
    *reinterpret_cast<uint4*>(dest) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16]);
    *reinterpret_cast<uint4*>(dest + 8) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16 + 8]);
  }
}

template<bool Pack = true>
inline void PackRows16(const std::uint16_t* input, std::uint16_t* output,
                       int rows, int columns, hipStream_t stream) {
  if (columns < 0 || columns % 16 || rows < 0)
    throw std::invalid_argument("K16 packing shape");
  if (rows && columns)
    PermuteK16<Pack>
        <<<dim3((columns + 63) / 64, (rows + 63) / 64), 256, 0, stream>>>(
            input, output, rows, columns);
}

// Both operands are [K/16, row, 16], so one aligned global read supplies a
// full matrix fragment. All projections reuse each token fragment.
template<int RowTile, int TokenTile, int RowWaves, int TokenWaves,
         size_t Outputs, class Output>
__global__ __launch_bounds__(32 * RowWaves * TokenWaves) void PackedProjection(
    const uint16_t* input, std::array<const uint16_t*, Outputs> weights,
    Output out, int tokens, int rows, int inner) {
  constexpr int nr = RowTile / (16 * RowWaves),
                nt = TokenTile / (16 * TokenWaves);
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int r0 = blockIdx.y * RowTile + (wave / TokenWaves) * nr * 16;
  const int t0 = blockIdx.x * TokenTile + (wave % TokenWaves) * nt * 16;
  Fragment accum[Outputs][nr][nt]{};
  for (int k = 0; k < inner / 16; ++k) {
    HalfFragment w[Outputs][nr];
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i)
#pragma unroll
      for (int r = 0; r < nr; ++r) {
        int row = min(r0 + 16 * r + lane % 16, rows - 1);
        __builtin_memcpy(&w[i][r], weights[i] + (size_t(k) * rows + row) * 16,
                         sizeof(HalfFragment));
      }
#pragma unroll
    for (int t = 0; t < nt; ++t) {
      HalfFragment x;
      int token = min(t0 + 16 * t + lane % 16, tokens - 1);
      __builtin_memcpy(&x, input + (size_t(k) * tokens + token) * 16,
                       sizeof(x));
#pragma unroll
      for (unsigned i = 0; i < Outputs; ++i)
#pragma unroll
        for (int r = 0; r < nr; ++r)
          accum[i][r][t] = Accumulate<true>(w[i][r], x, accum[i][r][t]);
    }
  }
#pragma unroll
  for (int t = 0; t < nt; ++t) {
    const int token = t0 + 16 * t + lane % 16;
#pragma unroll
    for (int r = 0; r < nr; ++r)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int row = r0 + 16 * r + 2 * j + lane / 16;
        if (token < tokens && row < rows) {
          float products[Outputs];
#pragma unroll
          for (unsigned i = 0; i < Outputs; ++i)
            products[i] = accum[i][r][t][j];
          out.Finish(token, row, products);
        }
      }
  }
}
template<size_t Outputs, class Output>
void ProjectPacked(const uint16_t* input,
                   std::array<const uint16_t*, Outputs> weights, Output out,
                   int tokens, int rows, int inner, hipStream_t stream) {
  if (inner <= 0 || inner % 16 || tokens < 0 || rows < 0)
    throw std::invalid_argument("K16 projection shape");
  if (!tokens || !rows)
    return;
  const auto launch = [&]<int M, int N, int WM, int WN>() {
    PackedProjection<M, N, WM, WN>
        <<<dim3((tokens + N - 1) / N, (rows + M - 1) / M), 32 * WM * WN, 0,
           stream>>>(input, weights, out, tokens, rows, inner);
  };
  if (rows < 128)
    launch.template operator()<16, 32, 1, 2>();
  else if (tokens <= 64 || (tokens <= 256 && rows <= inner))
    launch.template operator()<128, 32, 2, 2>();
  else if constexpr (Outputs > 1)
    launch.template operator()<128, 128, 4, 2>();
  else
    launch.template operator()<256, 128, 4, 2>();
}
}  // namespace gufo::hip::gemm
