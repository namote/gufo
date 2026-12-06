#if defined(ENGINE_ENABLE_HIP)
#include <stdexcept>

#include "src/core/hip/detail/hadamard.hpp"
#include "src/kernels/rocm/ggml/prefill.hpp"
#include "src/kernels/rocm/ggml/projection.hpp"
#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/hadamard.hpp"

namespace gufo::hip {

// opt-c173-norm-quant: optional residual add, RMSNorm, and the tiled Q8_1
// quantization in one pass.
//
// Every projection reading the SSM pre-norm and the FFN norm is Q8_0, so the
// FP32 normed row and the BF16 staging copy the old chain produced were both
// dead: RMSNorm wrote 42 MB + 21 MB per layer at batch 2048 and the quantizer
// read the 21 MB straight back. Staging the row in LDS removes the rest of the
// traffic -- the reduction and the normalization share one global read, and
// with `residual` the preceding ResidualAdd pass disappears as well. Per norm
// at batch 2048 that is 221 MB of round trips down to 137 MB.
//
// The sum-of-squares reduction is the same loop and the same tree as
// BatchedRMSNormKernel, and folding the residual in registers gives the same
// FP32 value the separate add would have stored, so `inv_rms` and every normed
// value are bit-identical to the unfused chain. Only the quantization input
// changes, from BF16 to the FP32 value it was rounded from, which strictly
// narrows the quantization error -- the same trade `opt-c164-swiglu-quant` and
// `opt-c172-fp32-quant` made.
//
// With Rotate the staged normed row is rotated in LDS (x' = H·D·x per
// 128-element segment) before the unchanged quantization loop.
template<bool StoreActivationSum, bool Rotate = false>
__global__ void BatchedFusedRMSNormQuantizeQ8_1Kernel(
    const float* __restrict__ x, const float* __restrict__ residual,
    const float* __restrict__ weight, float* __restrict__ sum_out,
    void* __restrict__ q8_out, std::size_t batch_size, std::size_t dim,
    float eps, const std::uint32_t* __restrict__ signs) {
  extern __shared__ float s_row[];
  const std::size_t b = blockIdx.x;
  if (b >= batch_size) {
    return;
  }

  const std::size_t tid = threadIdx.x;
  const std::size_t block_size = blockDim.x;
  const float* in_row = x + (b * dim);
  const float* res_row = (residual != nullptr) ? residual + (b * dim) : nullptr;
  float* sum_row = (sum_out != nullptr) ? sum_out + (b * dim) : nullptr;

  // Single pass over global memory: the row is staged in LDS so neither the
  // reduction nor the normalization re-reads it.
  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < dim; i += block_size) {
    float val = in_row[i];
    if (res_row != nullptr) {
      val += res_row[i];
      if (sum_row != nullptr) {
        sum_row[i] = val;
      }
    }
    s_row[i] = val;
    sum_sq += val * val;
  }

  __shared__ float s_sum[256];
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::size_t stride = block_size / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }

  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);

  for (std::size_t i = tid; i < dim; i += block_size) {
    const float w = (weight != nullptr) ? weight[i] : 1.0F;
    s_row[i] = (s_row[i] * inv_rms) * w;
  }
  __syncthreads();
  if constexpr (Rotate) {
    hadamard::RotateRowSegments<32>(s_row, dim, signs,
                                    static_cast<unsigned>(tid),
                                    static_cast<unsigned>(block_size));
    __syncthreads();
  }

  // One wave per 32-element quantization block, matching
  // the tiled activation layout's per-block scale and rounding exactly.
  const std::size_t num_blocks = dim / 32;
  const std::size_t lane_id = tid & 31u;
  const std::size_t wave_id = tid >> 5u;
  const std::size_t waves = block_size >> 5u;
  for (std::size_t blk = wave_id; blk < num_blocks; blk += waves) {
    const float val = s_row[(blk * 32) + lane_id];
    const auto sample = QuantizeQ8WaveLane(val);
    StoreQ8ActLane<StoreActivationSum>(q8_out, batch_size, num_blocks, b, blk,
                                       lane_id, sample.scale, sample.code);
  }
}

// opt-c174-ssm-epilogue-quant: the SSM per-head post-RMSNorm + SiLU gate
// writing the tiled Q8_1 activation directly.
//
// The gated output's only consumer is the Q8_0 `ssm_out` projection, so the
// FP32 row was written and read straight back by the quantizer: 214 MB of round
// trips per layer at batch 2048 against 114 MB for one pass. The head's value
// dimension is a multiple of 32, so a block that owns one (head, token) already
// owns whole quantization blocks and needs no extra communication.
//
// The RMS reduction is the same warp butterfly, the same four-way cross-warp
// sum in the same order, and the same epsilon as BatchedSSMPostNormGateKernel,
// so every gated value is bit-identical to that kernel; only the quantization
// input changes from a re-read FP32 store to the register it came from, which
// is the same value.
//
// With Rotate (val_dim == 128, so a head is one rotation segment) the gated
// head is rotated in LDS before the unchanged quantization.
template<bool StoreActivationSum, bool Rotate = false>
__global__ void BatchedFusedSSMPostNormGateQuantizeQ8_1Kernel(
    const float* __restrict__ raw_out, const float* __restrict__ ssm_norm,
    const float* __restrict__ gate, void* __restrict__ q8_out,
    std::size_t batch_size, std::size_t inner_size, std::uint32_t num_heads,
    std::uint32_t val_dim, const std::uint32_t* __restrict__ signs) {
  const std::size_t h = blockIdx.x;
  const std::size_t t = blockIdx.y;
  if (h >= num_heads || t >= batch_size) {
    return;
  }

  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;

  const float* in_h = raw_out + (t * inner_size) + (h * val_dim);

  const float in_val = (tid < val_dim) ? in_h[tid] : 0.0F;
  float o_sq = in_val * in_val;
  for (int offset = 16; offset > 0; offset >>= 1) {
    o_sq += __shfl_xor(o_sq, offset);
  }

  __shared__ float s_warp_rms[4];
  if (lane_id == 0) {
    s_warp_rms[warp_id] = o_sq;
  }
  __syncthreads();

  __shared__ float s_inv_rms;
  if (tid == 0) {
    const float total_o_sq =
        s_warp_rms[0] + s_warp_rms[1] + s_warp_rms[2] + s_warp_rms[3];
    const float mean_sq = total_o_sq / static_cast<float>(val_dim);
    s_inv_rms = rsqrtf(mean_sq + 1e-6F);
  }
  __syncthreads();

  if (tid >= val_dim) {
    return;
  }
  const float normed = in_val * s_inv_rms;
  const float w = (ssm_norm != nullptr) ? ssm_norm[tid] : 1.0F;
  float val = normed * w;
  if (gate != nullptr) {
    const float g = (gate + (t * inner_size))[(h * val_dim) + tid];
    const float sig = 1.0F / (1.0F + expf(-g));
    val *= (g * sig);
  }
  if constexpr (Rotate) {
    // Every thread is live: val_dim == blockDim.x == 128.
    __shared__ float s_head[hadamard::kSegment];
    s_head[tid] = val;
    __syncthreads();
    hadamard::RotateRowSegments<32>(
        s_head, hadamard::kSegment, signs + (h * val_dim) / 32,
        static_cast<unsigned>(tid), hadamard::kSegment);
    __syncthreads();
    val = s_head[tid];
  }

  // Each wave of the block owns one whole 32-element quantization block.
  const std::size_t num_blocks = inner_size / 32;
  const std::size_t blk = ((h * val_dim) + tid) / 32;
  const auto sample = QuantizeQ8WaveLane(val);
  StoreQ8ActLane<StoreActivationSum>(q8_out, batch_size, num_blocks, t, blk,
                                     lane_id, sample.scale, sample.code);
}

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
  const float silu_g = g / (1.0F + expf(-g));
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
      const float silu_g = g / (1.0F + expf(-g));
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

void LaunchQuantizeActivationQ8_1(const void* bf16_x, void* q8_1_out,
                                  std::size_t batch, std::size_t k,
                                  hipStream_t stream) {
  w8a8::QuantizeTiled<w8a8::Layout::kInlineWithSum>(
      static_cast<const hip_bfloat16*>(bf16_x), q8_1_out, nullptr, batch, k,
      stream);
}

bool IsFusedSSMEpilogueQuantizeQ8_1Supported(std::uint32_t val_dim,
                                             std::size_t inner_size) noexcept {
  // One block owns one (head, token) and quantizes its own whole blocks, so the
  // value dimension has to be a multiple of 32 and fit the 128-thread block the
  // RMS reduction is written for.
  return val_dim != 0 && val_dim <= 128 && (val_dim % 32) == 0 &&
         (inner_size % 32) == 0;
}

void LaunchBatchedFusedSSMPostNormGateQuantizeQ8_1(
    const float* raw_out, const float* ssm_norm, const float* gate,
    void* q8_1_out, std::size_t batch_size, std::size_t inner_size,
    std::uint32_t num_heads, std::uint32_t val_dim, hipStream_t stream,
    const std::uint32_t* signs) {
  if (batch_size == 0 || num_heads == 0 || val_dim == 0) {
    return;
  }
  const dim3 grid(num_heads, static_cast<unsigned int>(batch_size));
  if (signs != nullptr) {
    if (val_dim != hadamard::kSegment) {
      throw std::invalid_argument(
          "rotated SSM epilogue requires a 128-element value head");
    }
    BatchedFusedSSMPostNormGateQuantizeQ8_1Kernel<true, true>
        <<<grid, 128, 0, stream>>>(raw_out, ssm_norm, gate, q8_1_out,
                                   batch_size, inner_size, num_heads, val_dim,
                                   signs);
  } else {
    BatchedFusedSSMPostNormGateQuantizeQ8_1Kernel<true>
        <<<grid, 128, 0, stream>>>(raw_out, ssm_norm, gate, q8_1_out,
                                   batch_size, inner_size, num_heads, val_dim,
                                   nullptr);
  }
  LaunchZeroQ8ActTail<true>(q8_1_out, batch_size, inner_size, stream);
}

bool IsFusedRMSNormQuantizeQ8_1Supported(std::size_t dim) noexcept {
  // The normed row is staged in LDS, so the row has to fit the 32 KiB a block
  // can hold alongside the reduction scratch, and the quantizer needs whole
  // 32-element blocks.
  return dim != 0 && (dim % 32) == 0 && (dim * sizeof(float)) <= 32768;
}

void LaunchBatchedFusedRMSNormQuantizeQ8_1(
    const float* x, const float* residual, const float* weight, float* sum_out,
    void* q8_1_out, std::size_t batch_size, std::size_t dim, float eps,
    hipStream_t stream) {
  if (batch_size == 0 || dim == 0) {
    return;
  }
  const unsigned int lds_bytes = static_cast<unsigned int>(dim * sizeof(float));
  BatchedFusedRMSNormQuantizeQ8_1Kernel<true>
      <<<static_cast<unsigned int>(batch_size), 256, lds_bytes, stream>>>(
          x, residual, weight, sum_out, q8_1_out, batch_size, dim, eps,
          nullptr);
  LaunchZeroQ8ActTail<true>(q8_1_out, batch_size, dim, stream);
}

void LaunchBatchedFusedRMSNormRotateQuantizeQ8_1(
    const float* x, const float* residual, const float* weight, float* sum_out,
    void* q8_1_out, std::size_t batch_size, std::size_t dim, float eps,
    const std::uint32_t* signs, hipStream_t stream) {
  if (batch_size == 0 || dim == 0) {
    return;
  }
  const unsigned int lds_bytes = static_cast<unsigned int>(dim * sizeof(float));
  BatchedFusedRMSNormQuantizeQ8_1Kernel<true, true>
      <<<static_cast<unsigned int>(batch_size), 256, lds_bytes, stream>>>(
          x, residual, weight, sum_out, q8_1_out, batch_size, dim, eps, signs);
  LaunchZeroQ8ActTail<true>(q8_1_out, batch_size, dim, stream);
}

void LaunchQuantizeActivationQ8_1FromFp32(const float* fp32_x, void* q8_1_out,
                                          std::size_t batch, std::size_t k,
                                          hipStream_t stream) {
  w8a8::QuantizeTiled<w8a8::Layout::kInlineWithSum>(fp32_x, q8_1_out, nullptr,
                                                    batch, k, stream);
}

void LaunchBatchedFusedSwiGLUQuantizeQ8_1(const float* gate, const float* up,
                                          void* q8_1_out, std::size_t batch,
                                          std::size_t k, hipStream_t stream) {
  if (batch == 0 || k == 0) {
    return;
  }
  const std::size_t num_blocks = k / 32;
  const std::size_t total_x_blocks = batch * num_blocks;
  constexpr unsigned int quant_threads = 256;
  constexpr unsigned int warps_per_tb = quant_threads / 32;
  const std::size_t quant_grid =
      (total_x_blocks + warps_per_tb - 1) / warps_per_tb;
  BatchedFusedSwiGLUQuantizeQ8_1Kernel<true>
      <<<static_cast<unsigned int>(quant_grid), quant_threads, 0, stream>>>(
          gate, up, q8_1_out, batch, k);
  LaunchZeroQ8ActTail<true>(q8_1_out, batch, k, stream);
}

void LaunchBatchedFusedSwiGLURotateQuantizeQ8_1(
    const float* gate, const float* up, void* q8_1_out, std::size_t batch,
    std::size_t k, const std::uint32_t* signs, hipStream_t stream) {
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

std::size_t QuantizedActivationBytes(std::size_t batch, std::size_t k) {
  return Q8ActTiledBytes(batch, k) + Q8ActSumBytes(batch, k);
}

void LaunchBatchedQuantGEMMPreQuantized(core::GgmlType type, const void* w,
                                        const void* q8_1_x, float* y,
                                        std::size_t batch, std::size_t m,
                                        std::size_t k, hipStream_t stream) {
  ggml::PrefillTiled(type, w, q8_1_x, y, batch, m, k, stream);
}

void LaunchBatchedDualQuantGEMMPreQuantized(
    core::GgmlType type, const void* w_gate, const void* w_up,
    const void* q8_1_x, float* y_gate, float* y_up, std::size_t batch,
    std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0) {
    return;
  }
  // The fused 16-row dual kernel shared one activation stage between the two
  // weight matrices, which mattered when a block owned only 16 rows. With the
  // 128-row blocked macro tile the activation panel is already cheap, and two
  // blocked launches measured faster than a blocked dual (23.0 vs 24.4 ms for
  // the FFN shape at batch 2048) because the dual doubles LDS and halves
  // occupancy. See opt-c163-blocked-dual in
  // docs/models/qwen3.8-27b/BENCHMARKS.md.
  LaunchBatchedQuantGEMMPreQuantized(type, w_gate, q8_1_x, y_gate, batch, m, k,
                                     stream);
  LaunchBatchedQuantGEMMPreQuantized(type, w_up, q8_1_x, y_up, batch, m, k,
                                     stream);
}

bool IsFusedSwiGluGemmEpilogueSupported(core::GgmlType type, std::size_t batch,
                                        std::size_t m,
                                        std::size_t q8_out_bytes) noexcept {
  return type == core::GgmlType::kQ8_0 && w8a8::SwiGluTiledShape(batch, m) &&
         Q8ActTiledBytes(batch, m) + Q8ActSumBytes(batch, m) <= q8_out_bytes;
}

void LaunchBatchedDualQuantGEMMSwiGLUQuantizeQ8_1(
    core::GgmlType type, const void* w_gate, const void* w_up,
    const void* q8_1_x, float* y_gate, void* q8_1_out, std::size_t batch,
    std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0) {
    return;
  }
  LaunchBatchedQuantGEMMPreQuantized(type, w_gate, q8_1_x, y_gate, batch, m, k,
                                     stream);
  w8a8::SwiGluTiledGemm(w_up, q8_1_x, y_gate, q8_1_out, batch, m, k, stream);
}

void LaunchBatchedQuantGEMMBf16(core::GgmlType type, const void* w,
                                const void* x, float* y, std::size_t n,
                                std::size_t m, std::size_t k,
                                hipStream_t stream) {
  if (!ggml::ProjectRows(type, w, static_cast<const hip_bfloat16*>(x), y, n, m,
                         k, k, m, stream))
    throw std::invalid_argument("unsupported GGML BF16 projection");
}
void LaunchBatchedQuantGEMMFp32(core::GgmlType type, const void* w,
                                const float* x, float* y, std::size_t n,
                                std::size_t m, std::size_t k,
                                hipStream_t stream) {
  if (!ggml::ProjectRows(type, w, x, y, n, m, k, k, m, stream))
    throw std::invalid_argument("unsupported GGML F32 projection");
}
void LaunchQ8KBlockGEMV(const void* w, core::GgmlType type, const float* x,
                        float* y, std::size_t m, std::size_t k,
                        hipStream_t stream) {
  LaunchBatchedQuantGEMMFp32(type, w, x, y, 1, m, k, stream);
}
}  // namespace gufo::hip
#endif
