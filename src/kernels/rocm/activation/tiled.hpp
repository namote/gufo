#pragma once
#include "src/core/hip/detail/hadamard.hpp"
#include "src/kernels/rocm/activation/swiglu.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"
namespace gufo::hip::activation {
template<bool StoreActivationSum>
__global__ void BatchedFusedSwiGLUQuantizeQ8_1Kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    void* __restrict__ y, std::size_t batch, std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * (blockDim.x >> 5u)) + (threadIdx.x >> 5u);
  const std::size_t lane_id = threadIdx.x & 31u;

  const std::size_t total_blocks = batch * num_blocks;
  if (b_idx >= total_blocks) {
    return;
  }

  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const std::size_t elem_idx = (tok * k) + (blk * 32) + lane_id;

  const float g = gate[elem_idx];
  const float u = up[elem_idx];
  const float silu_g = GatedValue(g, g);
  const float val = silu_g * u;

  const auto sample = QuantizeQ8WaveLane(val);
  StoreQ8ActLane<StoreActivationSum>(y, batch, num_blocks, tok, blk, lane_id,
                                     sample.scale, sample.code);
}

// SwiGLU, rotation and tiled Q8_1 quantization for a rotated ffn_down input.
// One wave owns one 128-element segment: lane l computes SwiGLU for elements
// 4l..4l+3 with BatchedFusedSwiGLUQuantizeQ8_1Kernel's arithmetic, the wave
// rotates the segment, stages it in LDS and then quantizes its four
// 32-element blocks with the unrotated kernel's per-block code.
template<bool StoreActivationSum>
__launch_bounds__(256) __global__
    void BatchedFusedSwiGLURotateQuantizeQ8_1Kernel(
        const float* __restrict__ gate, const float* __restrict__ up,
        void* __restrict__ y, std::size_t batch, std::size_t k,
        const std::uint32_t* __restrict__ signs) {
  __shared__ float s_segment[8][hadamard::kSegment];
  const std::size_t row_segments = k / hadamard::kSegment;
  const std::size_t wave = threadIdx.x >> 5u;
  const std::size_t segment = (blockIdx.x * (blockDim.x >> 5u)) + wave;
  const std::size_t lane_id = threadIdx.x & 31u;
  // Waves past the end stay for the barrier below.
  const bool active = segment < batch * row_segments;
  const std::size_t tok = segment / row_segments;
  const std::size_t seg = segment % row_segments;
  const std::size_t base = (tok * k) + (seg * hadamard::kSegment);
  float* staged = s_segment[wave];
  if (active) {
    float v[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const std::size_t elem_idx = base + (lane_id * 4) + j;
      const float g = gate[elem_idx];
      const float u = up[elem_idx];
      const float silu_g = GatedValue(g, g);
      v[j] = silu_g * u;
    }
    hadamard::RotateSegmentLanes<4>(
        v, signs + seg * hadamard::kSignWordsPerSegment,
        static_cast<unsigned>(lane_id));
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      staged[(lane_id * 4) + j] = v[j];
    }
  }
  __syncthreads();
  if (!active) {
    return;
  }
  const std::size_t num_blocks = k / 32;
#pragma unroll
  for (unsigned b = 0; b < 4; ++b) {
    const float val = staged[(b * 32) + lane_id];
    const auto sample = QuantizeQ8WaveLane(val);
    StoreQ8ActLane<StoreActivationSum>(y, batch, num_blocks, tok, (seg * 4) + b,
                                       lane_id, sample.scale, sample.code);
  }
}

template<bool WithSum>
inline void SwiGluTiled(const float* gate, const float* up, void* q8_1_out,
                        std::size_t batch, std::size_t k, hipStream_t stream) {
  if (batch == 0 || k == 0) {
    return;
  }
  const std::size_t num_blocks = k / 32;
  const std::size_t total_x_blocks = batch * num_blocks;
  constexpr unsigned int quant_threads = 256;
  constexpr unsigned int warps_per_tb = quant_threads / 32;
  const std::size_t quant_grid =
      (total_x_blocks + warps_per_tb - 1) / warps_per_tb;
  BatchedFusedSwiGLUQuantizeQ8_1Kernel<WithSum>
      <<<static_cast<unsigned int>(quant_grid), quant_threads, 0, stream>>>(
          gate, up, q8_1_out, batch, k);
  if constexpr (WithSum)
    LaunchZeroQ8ActTail<true>(q8_1_out, batch, k, stream);
}

inline void SwiGluRotatedTiled(const float* gate, const float* up,
                               void* q8_1_out, std::size_t batch, std::size_t k,
                               const std::uint32_t* signs, hipStream_t stream) {
  if (batch == 0 || k == 0) {
    return;
  }
  const std::size_t segments = batch * (k / hadamard::kSegment);
  constexpr unsigned int quant_threads = 256;
  constexpr unsigned int waves_per_tb = quant_threads / 32;
  BatchedFusedSwiGLURotateQuantizeQ8_1Kernel<true>
      <<<static_cast<unsigned int>((segments + waves_per_tb - 1) /
                                   waves_per_tb),
         quant_threads, 0, stream>>>(gate, up, q8_1_out, batch, k, signs);
  LaunchZeroQ8ActTail<true>(q8_1_out, batch, k, stream);
}

}  // namespace gufo::hip::activation
