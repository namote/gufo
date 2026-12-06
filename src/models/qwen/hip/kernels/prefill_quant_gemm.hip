#if defined(ENGINE_ENABLE_HIP)
#include <stdexcept>

#include "src/core/hip/detail/hadamard.hpp"
#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/models/qwen/hip/kernels/prefill_quant_gemm.hpp"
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
__launch_bounds__(256) __global__ void BatchedFusedSwiGLURotateQuantizeQ8_1Kernel(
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

template<typename Input>
__global__ void BatchedQuantGEMVKernel(core::GgmlType type,
                                       const void* __restrict__ w,
                                       const Input* __restrict__ x,
                                       float* __restrict__ y, std::size_t m,
                                       std::size_t k) {
  constexpr std::size_t kWarp = 32;
  const std::size_t warp_id = threadIdx.x / kWarp;
  const std::size_t lane = threadIdx.x % kWarp;
  const std::size_t warps_per_block = blockDim.x / kWarp;

  const std::size_t b = blockIdx.y;
  const std::size_t row = blockIdx.x * warps_per_block + warp_id;
  if (row >= m) {
    return;
  }

  const float dot =
      QuantWarpBlockDot<Input>(type, w, row, x + (b * k), k, lane, 0, 1);
  if (lane == 0) {
    y[(b * m) + row] = dot;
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

// opt-q4kxl: two-level dispatch for SmallBatchKQuantExactFp32GEMMKernel --
// exact batch width (a padded width would stage and multiply activations no
// output consumes) crossed with weight format.
// Sixteen warps per block, not eight: the staged activation tile is shared by
// every warp in the block, so doubling the warps halves the staging cost per
// output row. This is the same shape opt-c18x-q8-vec-smallbatch settled on for
// the Q8_0 vec kernel.
constexpr std::size_t kKQuantSmallBatchWarps = 16;
constexpr std::size_t kKQuantSmallBatchRowsPerWave = 2;

static_assert(FitsSmallBatch32BitIndices(8, 17408, 5120, 3520));
static_assert(FitsSmallBatch32BitIndices(8, 248320, 5120, 4200));
static_assert(FitsSmallBatch32BitIndices(2, 17408, 5120, 3520));
static_assert(FitsSmallBatch32BitIndices(2, 248320, 5120, 4200));
static_assert(!FitsSmallBatch32BitIndices(2, 1, 1ULL << 31, 1));
static_assert(!FitsSmallBatch32BitIndices(2, 1ULL << 31, 1, 1));
static_assert(!FitsSmallBatch32BitIndices(8, 1, 1ULL << 29, 1));
static_assert(!FitsSmallBatch32BitIndices(8, 1ULL << 29, 1, 1));
static_assert(!FitsSmallBatch32BitIndices(8, 65536, 131072, 90112));
static_assert(!FitsSmallBatch32BitIndices(8, 1, 1, 0));

template<std::size_t RowsPerWave, core::GgmlType WType>
void LaunchKQuantSmallBatchTyped(const void* w, const float* fp32_x, float* y,
                                 std::size_t batch, std::size_t m,
                                 std::size_t k, dim3 grid, dim3 block,
                                 hipStream_t stream) {
  const auto launch = [&]<std::size_t Batch>() {
    // Adjacent gate/up tensors use the same kernel with twice as many rows.
    const bool ffn_up = (m == 17408 || (Batch >= 2 && m == 34816)) && k == 5120;
    if constexpr (Batch >= 3 && (WType == core::GgmlType::kIQ4_NL ||
                                 WType == core::GgmlType::kIQ3_S ||
                                 WType == core::GgmlType::kQ6_K ||
                                 WType == core::GgmlType::kIQ4_XS)) {
      const bool ffn_down = m == 5120 && k == 17408;
      // The remaining mixed formats benefit from four-row activation reuse
      // at these shapes and widths. Keep narrower batches where reuse loses.
      const bool reuse_four_rows =
          (WType == core::GgmlType::kIQ4_NL &&
           ((m == 17408 && k == 5120) || (Batch >= 5 && ffn_down))) ||
          (WType == core::GgmlType::kIQ3_S && (Batch == 3 || Batch >= 5) &&
           ffn_down) ||
          (WType == core::GgmlType::kQ6_K &&
           ((Batch >= 6 && m == 5120 && k == 6144) ||
            (Batch == 8 && m == 10240 && k == 5120))) ||
          (WType == core::GgmlType::kIQ4_XS &&
           ((m == 5120 && k == 6144) ||
            (Batch == 8 && k == 5120 && (m == 10240 || m == 12288))));
      if (reuse_four_rows) {
        SmallBatchKQuantExactFp32GEMMKernel<16, Batch, 4, WType, 1, 4, 1, true>
            <<<(m + 63) / 64, 512, 0, stream>>>(w, fp32_x, y, m, k);
        return;
      }
    }
    if constexpr (WType == core::GgmlType::kIQ4_XS &&
                  (Batch == 2 || Batch == 3 || Batch == 4 || Batch == 5 ||
                   Batch == 7)) {
      const bool up = ffn_up;
      const bool down = m == 5120 && k == 17408;
      if (up || (Batch != 4 && down)) {
        const auto launch_rows = [&]<std::size_t Tiles>() {
          SmallBatchKQuantExactFp32GEMMKernel<16, Batch, 4, WType, Tiles, 4, 1,
                                              true>
              <<<(m + 63) / 64, 512, 0, stream>>>(w, fp32_x, y, m, k);
        };
        if constexpr (Batch == 3) {
          if (up) {
            launch_rows.template operator()<1>();
          } else {
            launch_rows.template operator()<2>();
          }
        } else {
          launch_rows.template operator()<2>();
        }
        return;
      }
    }
    if constexpr (WType == core::GgmlType::kIQ4_XS && Batch == 8) {
      if ((ffn_up) || (m == 5120 && k == 17408)) {
        SmallBatchKQuantExactFp32GEMMKernel<8, Batch, 4, WType, 1, 4, 1, true>
            <<<(m + 31) / 32, 256, 0, stream>>>(w, fp32_x, y, m, k);
        return;
      }
    }
    if constexpr (Batch >= 2 && (WType == core::GgmlType::kQ4_K ||
                                 WType == core::GgmlType::kQ5_K)) {
      if (FitsSmallBatch32BitIndices(Batch, m, k,
                                     quant::QuantizedRowBytes(WType, k))) {
        if constexpr (WType == core::GgmlType::kQ4_K) {
          const bool up = ffn_up;
          const bool down = m == 5120 && k == 17408;
          // Four rows share two staged tiles. Widths five and six benefit
          // only for the longer down projection.
          if (down || (up && Batch != 5 && Batch != 6)) {
            SmallBatchKQuantExactFp32GEMMKernel<16, Batch, 4, WType, 2, 4, 1,
                                                true>
                <<<(m + 63) / 64, 512, 0, stream>>>(w, fp32_x, y, m, k);
            return;
          }
        }
        if constexpr (WType == core::GgmlType::kQ5_K && Batch <= 6) {
          const auto launch_rows = [&]<std::size_t Tiles,
                                       std::size_t TokensPerStep = Batch,
                                       std::uint32_t Waves = 16>() {
            SmallBatchKQuantExactFp32GEMMKernel<Waves, Batch, 4, WType, Tiles,
                                                4, 1, true, TokensPerStep>
                <<<(m + Waves * 4 - 1) / (Waves * 4), Waves * 32, 0, stream>>>(
                    w, fp32_x, y, m, k);
          };
          // Short adaptive blocks frequently use these medium projections.
          // Reuse four rows only at widths/shapes with measured gains.
          if constexpr (Batch == 5) {
            if (m == 6144 && k == 5120) {
              launch_rows.template operator()<1, Batch, 8>();
              return;
            }
            if (m == 5120 && k == 6144) {
              launch_rows.template operator()<1>();
              return;
            }
          }
          if constexpr (Batch == 5 || Batch == 6) {
            if ((m == 5120 && k == 6144) ||
                (k == 5120 && (m == 6144 || m == 10240 || m == 12288))) {
              launch_rows.template operator()<2>();
              return;
            }
          }
          // Reuse four output rows for the FFNs and selected smaller
          // projections, including the shortest speculative blocks.
          if constexpr (Batch == 2) {
            if ((m == 5120 && k == 6144) || (m == 10240 && k == 5120)) {
              launch_rows.template operator()<2>();
              return;
            }
          }
          if constexpr (Batch == 4) {
            if (m == 5120 && k == 6144) {
              launch_rows.template operator()<1, 2>();
              return;
            }
            if (m == 6144 && k == 5120) {
              launch_rows.template operator()<1>();
              return;
            }
          }
          if (m == 5120 && k == 17408) {
            if constexpr (Batch == 4) {
              launch_rows.template operator()<1, 2>();
            } else if constexpr (Batch == 5) {
              launch_rows.template operator()<1>();
            } else {
              launch_rows.template operator()<2>();
            }
            return;
          }
          if constexpr (Batch == 2 || Batch == 3 || Batch == 5) {
            if (ffn_up) {
              launch_rows.template operator()<2>();
              return;
            }
          }
        }
        if constexpr (WType == core::GgmlType::kQ5_K && Batch >= 7) {
          const auto launch_rows = [&]<std::uint32_t Waves,
                                       std::size_t TokensPerStep = Batch>() {
            SmallBatchKQuantExactFp32GEMMKernel<Waves, Batch, 4, WType, 1, 4, 1,
                                                true, TokensPerStep>
                <<<(m + Waves * 4 - 1) / (Waves * 4), Waves * 32, 0, stream>>>(
                    w, fp32_x, y, m, k);
          };
          // These batch-8 projections finish one token's dots at a time.
          // The long FFN down projection shares staging across more waves.
          if constexpr (Batch == 8) {
            if (m == 5120 && k == 17408) {
              launch_rows.template operator()<16, 1>();
              return;
            }
            if ((m == 5120 && k == 6144) ||
                (k == 5120 && (m == 1024 || m == 6144 || m == 10240 ||
                               m == 12288 || m == 17408 || m == 34816))) {
              launch_rows.template operator()<8, 1>();
              return;
            }
          }
          launch_rows.template operator()<8>();
          return;
        } else {
          constexpr bool kDoubleStage =
              (WType == core::GgmlType::kQ4_K && Batch >= 5) ||
              (WType == core::GgmlType::kQ5_K && Batch >= 5 && Batch <= 6);
          if constexpr (kDoubleStage) {
            if ((ffn_up) || (m == 5120 && k == 17408)) {
              SmallBatchKQuantExactFp32GEMMKernel<kKQuantSmallBatchWarps, Batch,
                                                  RowsPerWave, WType, 2, 12, 1,
                                                  true>
                  <<<grid, block, 0, stream>>>(w, fp32_x, y, m, k);
              return;
            }
          }
          SmallBatchKQuantExactFp32GEMMKernel<
              kKQuantSmallBatchWarps, Batch, RowsPerWave, WType, 1, 12, 1, true>
              <<<grid, block, 0, stream>>>(w, fp32_x, y, m, k);
          return;
        }
      }
    }
    // At the large FFN shapes, two tiles halve staging barriers. Select only
    // the widths/formats that benefit: notably Q4 batch 7 also avoids spills.
    constexpr bool kDoubleStage =
        (WType == core::GgmlType::kQ4_K && Batch >= 5) ||
        (WType == core::GgmlType::kQ5_K && (Batch == 6 || Batch == 7)) ||
        (WType == core::GgmlType::kIQ4_XS &&
         (Batch == 5 || Batch == 6 || Batch == 8));
    if constexpr (kDoubleStage) {
      if ((ffn_up) || (m == 5120 && k == 17408)) {
        SmallBatchKQuantExactFp32GEMMKernel<kKQuantSmallBatchWarps, Batch,
                                            RowsPerWave, WType, 2>
            <<<grid, block, 0, stream>>>(w, fp32_x, y, m, k);
        return;
      }
    }
    // Q4 batch 7 finishes one token's dots at a time: the whole step spilled
    // here, and token step 1 is 17-19 % faster (FN-F). Same products and
    // order.
    constexpr std::size_t kTokensPerStep =
        WType == core::GgmlType::kQ4_K && Batch == 7 ? 1 : Batch;
    SmallBatchKQuantExactFp32GEMMKernel<kKQuantSmallBatchWarps, Batch,
                                        RowsPerWave, WType, 1, 12, 1, false,
                                        kTokensPerStep>
        <<<grid, block, 0, stream>>>(w, fp32_x, y, m, k);
  };
#define GUFO_KQUANT_SMALL_BATCH(N)   \
  case N:                            \
    launch.template operator()<N>(); \
    return;
  switch (batch) {
    GUFO_KQUANT_SMALL_BATCH(1)
    GUFO_KQUANT_SMALL_BATCH(2)
    GUFO_KQUANT_SMALL_BATCH(3)
    GUFO_KQUANT_SMALL_BATCH(4)
    GUFO_KQUANT_SMALL_BATCH(5)
    GUFO_KQUANT_SMALL_BATCH(6)
    GUFO_KQUANT_SMALL_BATCH(7)
    GUFO_KQUANT_SMALL_BATCH(8)
    default:
      return;
  }
#undef GUFO_KQUANT_SMALL_BATCH
}

void LaunchKQuantSmallBatchByType(core::GgmlType type, const void* w,
                                  const float* fp32_x, float* y,
                                  std::size_t batch, std::size_t m,
                                  std::size_t k, dim3 grid, dim3 block,
                                  hipStream_t stream) {
  if (detail::TryLaunchKQuantSmallBatchWave64(type, w, fp32_x, y, batch, m, k,
                                              stream)) {
    return;
  }
  constexpr std::size_t RowsPerWave = 3;
  switch (type) {
    case core::GgmlType::kQ4_K:
      if (batch == 8 && k == 5120 && m == 1280) {
        SmallBatchKQuantExactFp32GEMMKernel<kKQuantSmallBatchWarps, 4,
                                            RowsPerWave, core::GgmlType::kQ4_K,
                                            1, 12, 2, true>
            <<<((m + 47) / 48) * 2, block, 0, stream>>>(w, fp32_x, y, m, k);
        return;
      }
      LaunchKQuantSmallBatchTyped<RowsPerWave, core::GgmlType::kQ4_K>(
          w, fp32_x, y, batch, m, k, grid, block, stream);
      return;
    case core::GgmlType::kQ5_K:
      LaunchKQuantSmallBatchTyped<RowsPerWave, core::GgmlType::kQ5_K>(
          w, fp32_x, y, batch, m, k, grid, block, stream);
      return;
    case core::GgmlType::kQ6_K: {
      // The large FFN projections reuse activations across three output rows.
      // Smaller batches keep two rows to avoid paying for unused capacity.
      if (batch >= 5 &&
          ((m == 17408 && k == 5120) || (m == 5120 && k == 17408))) {
        const auto launch_ffn = [&]<std::size_t Batch>() {
          SmallBatchKQuantExactFp32GEMMKernel<kKQuantSmallBatchWarps, Batch, 3,
                                              core::GgmlType::kQ6_K, 2, 1, 1,
                                              true>
              <<<(m + 47) / 48, block, 0, stream>>>(w, fp32_x, y, m, k);
        };
        switch (batch) {
          case 5:
            launch_ffn.template operator()<5>();
            return;
          case 6:
            launch_ffn.template operator()<6>();
            return;
          case 7:
            launch_ffn.template operator()<7>();
            return;
          case 8:
            launch_ffn.template operator()<8>();
            return;
          default:
            break;
        }
      }
      // The vocabulary projection reuses activations across three output
      // rows and two consecutive tiles, retaining the scalar sum order.
      // The Qwen27B head also benefits at shorter verification widths.
      if (((batch >= 2 && batch <= 6) && m == 248320 && k == 5120) ||
          ((batch == 7 || batch == 8) && m >= 65536)) {
        constexpr std::size_t kHeadRows = kKQuantSmallBatchWarps * 3;
        const auto launch_head = [&]<std::size_t Batch>() {
          const auto launch_indices = [&]<bool Narrow>() {
            SmallBatchKQuantExactFp32GEMMKernel<kKQuantSmallBatchWarps, Batch,
                                                3, core::GgmlType::kQ6_K, 2, 1,
                                                1, Narrow>
                <<<(m + kHeadRows - 1) / kHeadRows, block, 0, stream>>>(
                    w, fp32_x, y, m, k);
          };
          if constexpr (Batch <= 6) {
            // These widths enter only for the bounded Qwen27B head above.
            launch_indices.template operator()<true>();
          } else if (FitsSmallBatch32BitIndices(
                         Batch, m, k,
                         quant::QuantizedRowBytes(core::GgmlType::kQ6_K, k))) {
            launch_indices.template operator()<true>();
          } else {
            launch_indices.template operator()<false>();
          }
        };
        switch (batch) {
          case 2:
            launch_head.template operator()<2>();
            break;
          case 3:
            launch_head.template operator()<3>();
            break;
          case 4:
            launch_head.template operator()<4>();
            break;
          case 5:
            launch_head.template operator()<5>();
            break;
          case 6:
            launch_head.template operator()<6>();
            break;
          case 7:
            launch_head.template operator()<7>();
            break;
          case 8:
            launch_head.template operator()<8>();
            break;
          default:
            break;
        }
        return;
      }
      // Other shapes retain two rows to bound register pressure.
      constexpr std::size_t kRowsPerBlock =
          kKQuantSmallBatchWarps * kKQuantSmallBatchRowsPerWave;
      const dim3 q6_grid(
          static_cast<unsigned int>((m + kRowsPerBlock - 1) / kRowsPerBlock));
      LaunchKQuantSmallBatchTyped<kKQuantSmallBatchRowsPerWave,
                                  core::GgmlType::kQ6_K>(
          w, fp32_x, y, batch, m, k, q6_grid, block, stream);
    }
      return;
    case core::GgmlType::kQ3_K:
      LaunchKQuantSmallBatchTyped<RowsPerWave, core::GgmlType::kQ3_K>(
          w, fp32_x, y, batch, m, k, grid, block, stream);
      return;
    case core::GgmlType::kIQ4_NL:
      LaunchKQuantSmallBatchTyped<RowsPerWave, core::GgmlType::kIQ4_NL>(
          w, fp32_x, y, batch, m, k, grid, block, stream);
      return;
    case core::GgmlType::kIQ4_XS:
      LaunchKQuantSmallBatchTyped<RowsPerWave, core::GgmlType::kIQ4_XS>(
          w, fp32_x, y, batch, m, k, grid, block, stream);
      return;
    case core::GgmlType::kIQ3_S:
      LaunchKQuantSmallBatchTyped<RowsPerWave, core::GgmlType::kIQ3_S>(
          w, fp32_x, y, batch, m, k, grid, block, stream);
      return;
    default:
      return;
  }
}

// opt-q4kxl: tile-configuration dispatch for WKQuantA8BlockedWmmaGEMMKernel.
// The configurations mirror the Q8_0 launcher exactly so the two paths share
// the same occupancy tuning.
template<core::GgmlType WType>
void LaunchKQuantWmmaGEMMTyped(const void* w, const void* q8_1_x, float* y,
                               std::size_t batch, std::size_t m, std::size_t k,
                               hipStream_t stream) {
  if (batch <= 8) {
    constexpr int kBM = 128;
    const dim3 grid(1, static_cast<unsigned int>((m + kBM - 1) / kBM));
    if (m >= (3 * k)) {
      WKQuantA8BlockedWmmaGEMMKernel<kBM, 32, 4, 4, 2, WType>
          <<<grid, 256, 0, stream>>>(w, q8_1_x, y, batch, m, k);
    } else {
      WKQuantA8BlockedWmmaGEMMKernel<kBM, 16, 4, 8, 1, WType>
          <<<grid, 256, 0, stream>>>(w, q8_1_x, y, batch, m, k);
    }
    return;
  }
  if (batch >= 96) {
    constexpr int kBM = 128;
    constexpr int kBN = 128;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    // WM=4/WN=2 (2 row subtiles and 4 token subtiles per wave). The mirror
    // shape WM=2/WN=4 halves the per-token activation sums the offset term
    // needs, but measured far worse -- pp2048 464 -> 372 -- because four row
    // subtiles per wave hold twice the A-fragment and scale state.
    WKQuantA8BlockedWmmaGEMMKernel<kBM, kBN, 2, 4, 2, WType>
        <<<grid, 256, 0, stream>>>(w, q8_1_x, y, batch, m, k);
    return;
  }
  constexpr int kBM = 128;
  constexpr int kBN = 64;
  const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                  static_cast<unsigned int>((m + kBM - 1) / kBM));
  WKQuantA8BlockedWmmaGEMMKernel<kBM, kBN, 4, 8, 1, WType>
      <<<grid, 256, 0, stream>>>(w, q8_1_x, y, batch, m, k);
}

void LaunchKQuantWmmaGEMM(core::GgmlType type, const void* w,
                          const void* q8_1_x, float* y, std::size_t batch,
                          std::size_t m, std::size_t k, hipStream_t stream) {
  switch (type) {
    case core::GgmlType::kQ4_K:
      LaunchKQuantWmmaGEMMTyped<core::GgmlType::kQ4_K>(w, q8_1_x, y, batch, m,
                                                       k, stream);
      return;
    case core::GgmlType::kQ5_K:
      LaunchKQuantWmmaGEMMTyped<core::GgmlType::kQ5_K>(w, q8_1_x, y, batch, m,
                                                       k, stream);
      return;
    case core::GgmlType::kQ6_K:
      LaunchKQuantWmmaGEMMTyped<core::GgmlType::kQ6_K>(w, q8_1_x, y, batch, m,
                                                       k, stream);
      return;
    case core::GgmlType::kQ3_K:
      LaunchKQuantWmmaGEMMTyped<core::GgmlType::kQ3_K>(w, q8_1_x, y, batch, m,
                                                       k, stream);
      return;
    case core::GgmlType::kIQ4_NL:
      LaunchKQuantWmmaGEMMTyped<core::GgmlType::kIQ4_NL>(w, q8_1_x, y, batch, m,
                                                         k, stream);
      return;
    case core::GgmlType::kIQ4_XS:
      LaunchKQuantWmmaGEMMTyped<core::GgmlType::kIQ4_XS>(w, q8_1_x, y, batch, m,
                                                         k, stream);
      return;
    case core::GgmlType::kIQ3_S:
      LaunchKQuantWmmaGEMMTyped<core::GgmlType::kIQ3_S>(w, q8_1_x, y, batch, m,
                                                        k, stream);
      return;
    default:
      return;
  }
}

void LaunchBatchedQuantGEMMPreQuantized(core::GgmlType type, const void* w,
                                        const void* q8_1_x, float* y,
                                        std::size_t batch, std::size_t m,
                                        std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0) {
    return;
  }
  if (type == core::GgmlType::kQ8_0) {
    w8a8::Gemm(w, q8_1_x, y, batch, m, k, stream);
    return;
  }
  if (detail::TryLaunchQuantPrefillWave64(type, w, q8_1_x, y, batch, m, k,
                                          stream)) {
    return;
  }
  // opt-q4kxl: every K-quant/IQ format in the UD-Q4_K_XL shard goes through the
  // generalized WMMA kernel. Without this the only prefill route for them was
  // BatchedQuantGEMVKernel, one warp per (row, token), which re-reads the whole
  // weight matrix once per token and is unusable at prefill batch.
  if (::gufo::quant::QuantizedBlockElements(type) != 0)
    LaunchKQuantWmmaGEMM(type, w, q8_1_x, y, batch, m, k, stream);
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

void LaunchBatchedQuantGEMM(core::GgmlType type, const void* w,
                            const void* bf16_x, float* y, std::size_t batch,
                            std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0) {
    return;
  }
  if (type == core::GgmlType::kBF16 || type == core::GgmlType::kF32) {
    return;
  }
  if (type == core::GgmlType::kQ8_K) {
    LaunchQ8KGemm(w, static_cast<const hip_bfloat16*>(bf16_x), y, batch, m, k,
                  stream);
    return;
  }
  if (type == core::GgmlType::kQ8_0) {
    void* activations = nullptr;
    if (k % 32 != 0)
      throw std::invalid_argument("Q8_0 GEMM needs whole K32 blocks");
    HIP_CHECK(hipMallocAsync(&activations, Q8ActTiledBytes(batch, k), stream));
    w8a8::QuantizeTiled<w8a8::Layout::kInline>(
        static_cast<const hip_bfloat16*>(bf16_x), activations, nullptr, batch,
        k, stream);
    LaunchBatchedQuantGEMMPreQuantized(type, w, activations, y, batch, m, k,
                                       stream);
    HIP_CHECK(hipFreeAsync(activations, stream));
    return;
  }

  constexpr std::size_t kWarp = 32;
  const std::size_t warps_per_block = 8;
  const std::size_t rows_per_block = warps_per_block;
  const std::size_t num_blocks_x = (m + rows_per_block - 1) / rows_per_block;
  const dim3 grid(static_cast<unsigned int>(num_blocks_x),
                  static_cast<unsigned int>(batch));
  const dim3 block(static_cast<unsigned int>(kWarp * warps_per_block));
  BatchedQuantGEMVKernel<hip_bfloat16><<<grid, block, 0, stream>>>(
      type, w, reinterpret_cast<const hip_bfloat16*>(bf16_x), y, m, k);
}

void LaunchBatchedQuantGEMMBf16(core::GgmlType type, const void* w,
                                const void* bf16_x, float* y, std::size_t batch,
                                std::size_t m, std::size_t k,
                                hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || type == core::GgmlType::kBF16 ||
      type == core::GgmlType::kF32) {
    return;
  }

  constexpr std::size_t kWarp = 32;
  constexpr std::size_t kWarpsPerBlock = 8;
  if (type == core::GgmlType::kQ8_K) {
    LaunchQ8KGemm(w, static_cast<const hip_bfloat16*>(bf16_x), y, batch, m, k,
                  stream);
    return;
  }
  if (type == core::GgmlType::kQ8_0) {
    LaunchQ8BlockGemm(w, static_cast<const hip_bfloat16*>(bf16_x), y, batch, m,
                      k, k, m, stream);
    return;
  }

  const std::size_t num_blocks_x = (m + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const dim3 grid(static_cast<unsigned int>(num_blocks_x),
                  static_cast<unsigned int>(batch));
  const dim3 block(static_cast<unsigned int>(kWarp * kWarpsPerBlock));
  BatchedQuantGEMVKernel<hip_bfloat16><<<grid, block, 0, stream>>>(
      type, w, reinterpret_cast<const hip_bfloat16*>(bf16_x), y, m, k);
}

namespace {

// Verification rows that one grouped launch serves faster than the routes
// below, measured on every Qwen27B projection shape (plan SKINNY.md). Above
// eight rows these GEMMs are compute bound, so the gain comes from removing
// the separate launch for leftover rows. Shapes that already have a complete
// single launch at a width keep it.
constexpr bool UseGroupedKQuant(core::GgmlType type, std::size_t rows,
                                std::size_t m, std::size_t k) noexcept {
  const bool q6 = type == core::GgmlType::kQ6_K;
  const bool supported = q6 || type == core::GgmlType::kQ4_K ||
                         type == core::GgmlType::kQ5_K ||
                         type == core::GgmlType::kIQ4_XS;
  if (!supported || rows < 9 || rows > 64)
    return false;
  // The key/value projections fit in cache; grouping wins at every width.
  const bool small =
      k == 5120 && m == 1024 && (q6 || type == core::GgmlType::kQ5_K);
  // Q6_K's attention query projection otherwise splits into eight-row
  // launches at every width.
  if (small || (q6 && m == 12288 && k == 5120))
    return true;
  if (rows > 16)
    return false;
  // Attention, SSM and individual FFN projections. Q6_K also replaces its
  // eight-row split for the packed FFN and the down projection; the other
  // formats already launch those widths once.
  return (k == 5120 && (m == 6144 || m == 10240 || m == 12288 || m == 17408 ||
                        (q6 && m == 34816))) ||
         (m == 5120 && (k == 6144 || (q6 && k == 17408)));
}

}  // namespace

void LaunchBatchedQuantGEMMFp32(core::GgmlType type, const void* w,
                                const float* fp32_x, float* y,
                                std::size_t batch, std::size_t m, std::size_t k,
                                hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || type == core::GgmlType::kBF16 ||
      type == core::GgmlType::kF32) {
    return;
  }

  if (type == core::GgmlType::kQ8_K) {
    LaunchQ8KGemm(w, fp32_x, y, batch, m, k, stream);
    return;
  }
  if (type == core::GgmlType::kQ8_0) {
    LaunchQ8BlockGemm(w, fp32_x, y, batch, m, k, k, m, stream);
    return;
  }

  if (batch > 8) {
    if (UseGroupedKQuant(type, batch, m, k)) {
      // Balanced groups of at most sixteen rows; only the last is partial.
      const std::size_t groups = (batch + 15) / 16;
      if (detail::TryLaunchKQuantGroupedWave64(type, w, fp32_x, y, batch,
                                               (batch + groups - 1) / groups, m,
                                               k, stream))
        return;
    }
    // Paired seven-row blocks avoid a separate tail on these projections.
    const bool individual_up =
        m == 17408 && k == 5120 &&
        (type == core::GgmlType::kQ4_K || type == core::GgmlType::kQ5_K ||
         type == core::GgmlType::kIQ4_XS || type == core::GgmlType::kQ3_K ||
         type == core::GgmlType::kIQ4_NL);
    const bool iq4_groups = type == core::GgmlType::kIQ4_XS &&
                            ((batch == 28 && ((m == 34816 && k == 5120) ||
                                              (m == 5120 && k == 17408))) ||
                             (batch == 42 && m == 5120 && k == 17408));
    if ((type == core::GgmlType::kQ6_K || type == core::GgmlType::kQ3_K ||
         type == core::GgmlType::kIQ4_NL ||
         (type == core::GgmlType::kQ5_K && m == 5120 && k == 6144) ||
         iq4_groups || (individual_up && batch <= 42)) &&
        batch <= 56 && batch % 14 == 0 &&
        detail::TryLaunchKQuantSmallBatchWave64(type, w, fp32_x, y, 14, m, k,
                                                stream, batch / 14)) {
      return;
    }
    // Cross-request verification can contain up to 64 rows. Reuse weights in
    // wider exact groups where measured, and keep the established small-batch
    // arithmetic for other projections and the final unpadded group.
    const bool exact_width = (m == 34816 && k == 5120) ||
                             (m == 5120 && k == 17408) ||
                             (type == core::GgmlType::kQ6_K &&
                              ((k == 5120 && (m == 248320 || m == 17408)) ||
                               (m == 5120 && k == 6144)));
    for (std::size_t offset = 0; offset < batch;) {
      const std::size_t remaining = batch - offset;
      const auto groups = std::min<std::size_t>(4, remaining / 16);
      if (groups > 1) {
        const bool launched = detail::TryLaunchKQuantSmallBatchWave64(
            type, w, fp32_x + offset * k, y + offset * m, 16, m, k, stream,
            groups);
        if (launched) {
          offset += groups * 16;
          continue;
        }
      }
      std::size_t width =
          (exact_width || (individual_up && remaining == 14)) && remaining > 8
              ? std::min<std::size_t>(16, remaining)
          : remaining >= 16 ? 16
          : remaining >= 12 ? 12
                            : 0;
      const float* input = fp32_x + offset * k;
      float* output = y + offset * m;
      if (width != 0 && detail::TryLaunchKQuantSmallBatchWave64(
                            type, w, input, output, width, m, k, stream)) {
        // The native dispatcher owns the qualified K-quant shapes.
      } else {
        width = std::min<std::size_t>(8, remaining);
        LaunchBatchedQuantGEMMFp32(type, w, input, output, width, m, k, stream);
      }
      offset += width;
    }
    return;
  }

  constexpr std::size_t kWarp = 32;
  constexpr std::size_t kWarpsPerBlock = 8;
  const std::size_t num_blocks_x = (m + kWarpsPerBlock - 1) / kWarpsPerBlock;
  // opt-q4kxl: K-quant/IQ formats share one weight stream across the whole
  // draft block instead of re-reading it per token.
  if (::gufo::hip::detail::IsNativeWmmaQuant(type) && batch <= 8) {
    // Exact width instantiations: a padded Batch would stage and multiply
    // activations that no output consumes.
    constexpr std::size_t kKWarpsPerBlock = kKQuantSmallBatchWarps;
    const dim3 block(static_cast<unsigned int>(kWarp * kKWarpsPerBlock));
    // Three rows with twelve waves is the retained geometry. Q6_K dispatches
    // two rows below because its extra scale state spills with three.
    constexpr std::size_t kRowsPerBlock = kKWarpsPerBlock * 3;
    const dim3 grid(
        static_cast<unsigned int>((m + kRowsPerBlock - 1) / kRowsPerBlock));
    LaunchKQuantSmallBatchByType(type, w, fp32_x, y, batch, m, k, grid, block,
                                 stream);
    return;
  }
  const dim3 grid(static_cast<unsigned int>(num_blocks_x),
                  static_cast<unsigned int>(batch));
  const dim3 block(static_cast<unsigned int>(kWarp * kWarpsPerBlock));
  BatchedQuantGEMVKernel<float>
      <<<grid, block, 0, stream>>>(type, w, fp32_x, y, m, k);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
