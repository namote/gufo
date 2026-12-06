#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/quant/wave_reduce.hpp"

namespace gufo::hip::gemm {
namespace {
constexpr unsigned WavesPerBlock = 16, Batch = 16, RowsPerWave = 3;
// Sixteen tokens share a cached BF16 weight vector while FP32 inputs for
// neighboring output rows are staged in LDS.
__global__ __launch_bounds__(WavesPerBlock * 32, 1) void StagedBf16(
    const hip_bfloat16* __restrict__ A, const float* __restrict__ X,
    float* __restrict__ Y, std::size_t M, std::size_t K) {
  const auto row_block = blockIdx.y;
  X += std::size_t(blockIdx.x) * Batch * K;
  Y += std::size_t(blockIdx.x) * Batch * M;
  constexpr std::size_t kValuesPerVector = 8;
  constexpr std::size_t kVectorsPerTile = 32;
  constexpr std::size_t kStride = kValuesPerVector + 4;
  constexpr std::size_t kTileStride = kVectorsPerTile * kStride;
  __shared__ float staged_x[Batch * kTileStride];

  const std::size_t lane = threadIdx.x & 31u;
  const std::size_t warp_id = threadIdx.x >> 5u;
  const std::size_t row_base =
      ((row_block * WavesPerBlock) + warp_id) * RowsPerWave;
  const std::size_t vector_count = K / kValuesPerVector;
  float sums[RowsPerWave][Batch] = {};

  for (std::size_t tile_base = 0; tile_base < vector_count;
       tile_base += kVectorsPerTile) {
    constexpr std::size_t kTileHalves = Batch * kVectorsPerTile * 2;
    for (std::size_t flat = threadIdx.x; flat < kTileHalves;
         flat += blockDim.x) {
      const std::size_t token = flat / (kVectorsPerTile * 2);
      const std::size_t within = flat % (kVectorsPerTile * 2);
      const std::size_t vector = within >> 1U;
      const std::size_t half = within & 1U;
      const std::size_t source_vector = tile_base + vector;
      float4 value = {0.0F, 0.0F, 0.0F, 0.0F};
      if (source_vector < vector_count) {
        value = *reinterpret_cast<const float4*>(
            X + (token * K) + (source_vector * kValuesPerVector) + (half * 4));
      }
      *reinterpret_cast<float4*>(staged_x + (token * kTileStride) +
                                 (vector * kStride) + (half * 4)) = value;
    }
    SyncKQuantTile();

    const std::size_t vector = tile_base + lane;
    if (vector < vector_count) {
      uint4 packed[RowsPerWave];
#pragma unroll
      for (std::size_t r = 0; r < RowsPerWave; ++r) {
        const std::size_t row = row_base + r;
        const std::size_t safe_row = row < M ? row : M - 1;
        packed[r] = reinterpret_cast<const uint4*>(A + safe_row * K)[vector];
      }
#pragma unroll
      for (std::size_t token = 0; token < Batch; ++token) {
        const float* input =
            staged_x + (token * kTileStride) + (lane * kStride);
        const float4 x0 = *reinterpret_cast<const float4*>(input);
        const float4 x1 = *reinterpret_cast<const float4*>(input + 4);
#pragma unroll
        for (std::size_t r = 0; r < RowsPerWave; ++r) {
          const auto* weights =
              reinterpret_cast<const hip_bfloat16*>(&packed[r]);
          sums[r][token] += (static_cast<float>(weights[0]) * x0.x) +
                            (static_cast<float>(weights[1]) * x0.y) +
                            (static_cast<float>(weights[2]) * x0.z) +
                            (static_cast<float>(weights[3]) * x0.w) +
                            (static_cast<float>(weights[4]) * x1.x) +
                            (static_cast<float>(weights[5]) * x1.y) +
                            (static_cast<float>(weights[6]) * x1.z) +
                            (static_cast<float>(weights[7]) * x1.w);
        }
      }
    }
    SyncKQuantTile();
  }

#pragma unroll
  for (std::size_t r = 0; r < RowsPerWave; ++r) {
    const float value = ReduceKQuantColumns<Batch, 16>(sums[r]);
    const std::size_t row = row_base + r;
    if ((lane & 1U) == 0 && row < M)
      Y[(lane / 2) * M + row] = value;
  }
}
}  // namespace

void StageBf16(const hip_bfloat16* w, const float* x, float* y,
               std::size_t groups, std::size_t m, std::size_t k,
               hipStream_t stream) {
  constexpr unsigned rows = WavesPerBlock * RowsPerWave;
  StagedBf16<<<dim3(groups, (m + rows - 1) / rows), WavesPerBlock * 32, 0,
               stream>>>(w, x, y, m, k);
}
}  // namespace gufo::hip::gemm
