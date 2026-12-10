#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/quant/wave_reduce.hpp"

namespace gufo::hip::gemm {
namespace {
constexpr unsigned WavesPerBlock = 16, Batch = 16;
// Sixteen tokens share a cached BF16 weight vector while FP32 inputs for
// neighboring output rows are staged in LDS. The last group may be partial:
// its missing token rows stage zeros and store nothing, and every live row
// keeps the full group's order.
template<unsigned RowsPerWave>
__global__ __launch_bounds__(WavesPerBlock * 32, 1) void StagedBf16(
    const hip_bfloat16* __restrict__ A, const float* __restrict__ X,
    float* __restrict__ Y, std::size_t M, std::size_t K, std::size_t tokens) {
  // Keep RowDots' order: fast math may otherwise fold the strip sum into the
  // running total.
#pragma clang fp reassociate(off)
  const auto row_block = blockIdx.y;
  X += std::size_t(blockIdx.x) * Batch * K;
  Y += std::size_t(blockIdx.x) * Batch * M;
  const std::size_t live = tokens - std::size_t(blockIdx.x) * Batch;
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
      if (source_vector < vector_count && token < live) {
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
        const float values[8] = {x0.x, x0.y, x0.z, x0.w,
                                 x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (std::size_t r = 0; r < RowsPerWave; ++r) {
          // RowDots' strip: one FMA chain per eight columns, then the add.
          sums[r][token] += DotStrip<8>(
              reinterpret_cast<const hip_bfloat16*>(&packed[r]), values, 0.F);
        }
      }
    }
    SyncKQuantTile();
  }

#pragma unroll
  for (std::size_t r = 0; r < RowsPerWave; ++r) {
    // WaveSum's descending tree and +0, so each token row equals the
    // narrow-batch RowDots result bit for bit.
    float value = ReduceKQuantColumns<Batch, 16>(sums[r]);
    asm("v_add_f32 %0, 0, %0" : "+v"(value));
    const std::size_t row = row_base + r;
    if ((lane & 1U) == 0 && row < M && lane / 2 < live)
      Y[(lane / 2) * M + row] = value;
  }
}
}  // namespace

// Three rows per wave share each staged input read. An output narrower
// than 32 such 48-row tiles leaves CUs idle (m 1024, k 5120: 22 blocks on
// 40 CUs); one row per wave gives it three times the blocks (16 tokens 106
// -> 93 us, KNOWHOW). Each row keeps the same order in both.
// gfx1151 occupancy threshold (40 CUs).
constexpr std::size_t kWideTiles = 32;
constexpr unsigned kWideRowsPerWave = 3;

std::size_t StagedBf16Tiles(std::size_t m) {
  constexpr std::size_t rows = WavesPerBlock * kWideRowsPerWave;
  return (m + rows - 1) / rows;
}

void StageBf16(const hip_bfloat16* w, const float* x, float* y,
               std::size_t tokens, std::size_t m, std::size_t k,
               hipStream_t stream) {
  const auto groups = static_cast<unsigned>((tokens + Batch - 1) / Batch);
  const auto launch = [&]<unsigned RowsPerWave>() {
    constexpr unsigned rows = WavesPerBlock * RowsPerWave;
    StagedBf16<RowsPerWave>
        <<<dim3(groups, (m + rows - 1) / rows), WavesPerBlock * 32, 0,
            stream>>>(w, x, y, m, k, tokens);
  };
  if (StagedBf16Tiles(m) >= kWideTiles)
    launch.template operator()<kWideRowsPerWave>();
  else
    launch.template operator()<1>();
}
}  // namespace gufo::hip::gemm
