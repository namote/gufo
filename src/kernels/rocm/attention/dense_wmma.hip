// Causal GQA over FP16 K/V. Score and value work use different LDS
// panels so the next QK tile can run before the previous PV tile retires.
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/core/hip/hip_utils.hpp"
#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/attention/kvarn.hpp"
#include "src/kernels/rocm/attention/paged.hpp"
#include "src/kernels/rocm/attention/paged_shape.hpp"
#include "src/kernels/rocm/attention/wmma_ops.hpp"
#include "src/kernels/rocm/kv/pack.hpp"

namespace gufo::hip {

namespace {

constexpr std::uint32_t kHeadDim = detail::kTiledAttentionHeadDim;
using attention::LoadFragment;
using attention::Wmma;
using v16h = attention::Fragment;
using v8f = attention::Accumulator;
constexpr std::uint32_t kWmmaHeads =
    2;  // query heads per block, must divide GQA
constexpr std::uint32_t kWmmaQueryRows = 16;
constexpr std::uint32_t kPackedQueryRows = 32;
constexpr std::uint32_t kWmmaKeys = 16;
constexpr std::uint32_t kWmmaKSteps = kHeadDim / 16;

// Row padding keeps a 16-byte-per-lane fragment read off a single bank group.
constexpr std::uint32_t kWmmaKStride = kHeadDim + 8;

}  // namespace

// External linkage on purpose: an anonymous-namespace kernel is dispatched with
// an empty name, and rocprofv3 then merges it into an unattributed "other"
// bucket -- 7.3% of a depth-8192 profile in this kernel's case.
//
template<std::uint32_t kQueryRows, std::uint32_t kKeys, bool kHeadMajor = false>
// LLVM 24 otherwise uses 241 VGPRs for packed V, crossing the six-wave
// allocation boundary. Keep six waves resident without changing the tiling.
__launch_bounds__(256, (__clang_major__ >= 24 && kHeadMajor) ? 6 : 2) __global__
    void WmmaCausalAttention(
        const float* __restrict__ q, const float* __restrict__ gate,
        const __half* __restrict__ k_cache_f16,
        const __half* __restrict__ v_cache_f16, KvBlockTable kv_table,
        float* __restrict__ out_context, std::uint32_t start_pos,
        std::size_t batch_size, float* __restrict__ lse_out,
        std::uint32_t key_begin, std::uint32_t first_query, unsigned kv_heads,
        unsigned gqa, unsigned gate_stride) {
  const auto kAttnWidth = std::size_t{kv_heads} * gqa * kHeadDim;
  const auto kKvWidth = std::size_t{kv_heads} * kHeadDim;
  const auto kGqa = gqa;
  constexpr std::uint32_t kRowBlocks = (kQueryRows / 16) * kWmmaHeads;
  // Keep the two independent QK partials per score at either query width.
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / 2;
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kSoftmaxLanes = 4;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(kKeys == 16 && kRowBlocks <= 4 && kQueryRows % 16 == 0);

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  const std::uint32_t query_start = first_query + blockIdx.x * kQueryRows;
  const std::uint32_t head_pair = blockIdx.y;
  const std::uint32_t kv_head = head_pair / (kGqa / kWmmaHeads);
  const std::uint32_t pair_in_group = head_pair % (kGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      (kv_head * kGqa) + (pair_in_group * kWmmaHeads);
  constexpr float attention_scale = 1.0F / 16.0F;

  // Row block -> (query head, 16-query sub-block of this block's rows).
  const auto row_block_head = [&](std::uint32_t rb) {
    return first_query_head + (rb % kWmmaHeads);
  };
  const auto row_block_offset = [&](std::uint32_t rb) {
    return (rb / kWmmaHeads) * 16;
  };

  alignas(16) __shared__ __half k_lds[kKeys][kWmmaKStride];
  alignas(16) __shared__ __half v_lds[kHeadMajor ? 1 : kHeadDim * kVtStride];
  using Scores = float __attribute__((ext_vector_type(4)));
  // Score and probability padding rotates the fragment reads across banks.
  alignas(16) __shared__ float s_lds[2][kRowBlocks][16][20];
  alignas(16) __shared__ __half p_lds[kRows][kKeys + 8];
  __shared__ float row_max[kRows];
  __shared__ float row_sum[kRows];
  __shared__ float row_scale[kRows];

  const std::uint32_t s_tile = wave % kRowBlocks;
  const std::uint32_t s_kh = wave / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
  if (wave < 2 * kRowBlocks) {
    const std::uint32_t local_query =
        query_start + row_block_offset(s_tile) + sub;
    const bool live = local_query < batch_size;
    const float* q_row =
        q + (static_cast<std::size_t>(local_query) * kAttnWidth) +
        (static_cast<std::size_t>(row_block_head(s_tile)) * kHeadDim);
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block, so both
  // halves of the head dimension stay evenly loaded.
  v8f o_acc[kRowBlocks][2] = {};
  // Each softmax row keeps the same four owner lanes across the key sweep.
  // Only the final statistics and each tile's rescale factor cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end =
      start_pos + static_cast<std::uint32_t>(batch_size);
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kQueryRows);

  // One key per lane for V, a 16-dim slice per thread. This costs a strided
  // global read but makes the transpose's LDS writes conflict-free, which is
  // worth 1.8x; a coalesced remapping was measured and is slower at depth.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  const std::size_t kv_stride = kHeadMajor ? kHeadDim : kKvWidth;
  const std::size_t head_offset = static_cast<std::size_t>(kv_head) * kHeadDim *
                                  (kHeadMajor ? context_end : 1);
  const auto* k_base = k_cache_f16 + head_offset;
  // Canonical rows sit where kv_table places them; the packed head-major copy
  // is contiguous.
  const auto row_of = [&](std::uint32_t key_position) -> std::size_t {
    if constexpr (kHeadMajor)
      return key_position;
    else
      return KvRowInLayer(kv_table, key_position);
  };

  using ValueFragment = std::conditional_t<kHeadMajor, v16h, uint4>;
  constexpr std::uint32_t kValueFragments = kHeadMajor ? 2 : kVRegs;
  const auto load_v = [&](std::uint32_t key_start, ValueFragment* dst) {
    if constexpr (kHeadMajor) {
      // Each wave consumes two dimension tiles. The temporary value layout
      // supplies their WMMA fragments directly, avoiding a repeated LDS
      // transpose and barrier for every 16-key tile.
      const std::size_t padded = (context_end + 15u) & ~std::size_t{15};
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
        const std::uint32_t dim = (wave + t * 8u) * 16u + sub;
        dst[t] = LoadFragment(
            v_cache_f16 +
            static_cast<std::size_t>(kv_head) * padded * kHeadDim +
            static_cast<std::size_t>(key_start / 16u) * kHeadDim * 16u +
            dim * 16u);
      }
    } else {
      const std::uint32_t key_position = key_start + v_key;
      const bool live = key_position < context_end;
      // Rows past context_end are never looked up. The lane's slice offset is
      // rebuilt from an opaque tid here: a per-lane 64-bit V base held across
      // the key loop spilled at 256 VGPRs; the rebuild is 13-18 % faster at
      // depth (FN-F).
      std::uint32_t opaque_tid = tid;
      asm volatile("" : "+v"(opaque_tid));
      const auto* src = v_cache_f16 + head_offset +
                        (opaque_tid / kKeys) * (kVRegs * 8) +
                        (live ? row_of(key_position) * kv_stride : 0);
#pragma unroll
      for (std::uint32_t j = 0; j < kVRegs; ++j) {
        dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes.
  const auto load_k = [&](std::uint32_t key_start, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = key_start + (idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      dst[n] = (key_position < context_end)
                   ? *reinterpret_cast<const uint4*>(
                         k_base + (row_of(key_position) * kv_stride) + d8)
                   : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const auto stage_k = [&](const uint4* data) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + n * 256;
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&k_lds[key_row][d8]) = data[n];
    }
  };

  const auto score = [&] {
    if (wave < 2 * kRowBlocks) {
      v8f s_acc = {};
      s_acc = attention::QkTile<kKStepsPerWave>(
          q_frag, &k_lds[sub][s_kh * kKStepsPerWave * 16], s_acc);
      // Each half writes its own slot, so the reader sums them instead of a
      // read-modify-write that would need a barrier between the halves.
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
  };
  const auto softmax = [&](std::uint32_t key_start) {
    if (tid < kRows * kSoftmaxLanes) {
      const std::uint32_t rg = tid / kSoftmaxLanes;
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr auto kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const std::uint32_t local_query =
          query_start + row_block_offset(rb) + row;
      const std::uint32_t absolute_query = start_pos + local_query;
      float part_max = -INFINITY;
      float vals[kPerLane];
      const auto column = seg * kPerLane;
      Scores lo, hi;
      __builtin_memcpy(
          &lo, __builtin_assume_aligned(&s_lds[0][rb][row][column], sizeof(lo)),
          sizeof(lo));
      __builtin_memcpy(
          &hi, __builtin_assume_aligned(&s_lds[1][rb][row][column], sizeof(hi)),
          sizeof(hi));
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t key_position = key_start + column + m;
        const bool valid = local_query < batch_size &&
                           key_position <= absolute_query &&
                           key_position < context_end;
        vals[m] = valid ? (lo[m] + hi[m]) : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, __shfl_xor(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p_lds[rg][(seg * kPerLane) + m] = static_cast<__half>(w);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += __shfl_xor(part_sum, off);
      }
      running_max = next_max;
      running_sum = (running_sum * prior_scale) + part_sum;
      if (seg == 0)
        row_scale[rg] = prior_scale;
    }
  };
  const auto stage_v = [&](const ValueFragment* data) {
    if constexpr (!kHeadMajor) {
#pragma unroll
      for (std::uint32_t j = 0; j < kVRegs; ++j) {
        const auto* packed = reinterpret_cast<const __half*>(&data[j]);
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          v_lds[((v_slice + (j * 8) + i) * kVtStride) + v_key] = packed[i];
        }
      }
    }
  };
  const auto accumulate = [&](std::uint32_t key_start,
                              const ValueFragment* values) {
    // The unpacked path shares each scale across both dimension tiles. Packed
    // V instead rescales immediately before PV, shortening register lifetimes
    // enough to retain six waves per SIMD with the causal-tail correction.
    if constexpr (!kHeadMajor) {
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
        float scale[8];
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
        }
#pragma unroll
        for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            o_acc[rb][t][i] *= scale[i];
          }
        }
      }
    }

    // Packed V is in registers: visit each row block's two dimension tiles
    // together, sharing its scales. Unpacked V comes from LDS: visit dimension
    // tiles first so the compiler can share their fragments across row blocks.
    // The order is compile-time constant and both paths keep the same
    // arithmetic.
#pragma unroll
    for (std::uint32_t outer = 0; outer < (kHeadMajor ? kRowBlocks : 2);
         ++outer) {
      float scale[8];
      if constexpr (kHeadMajor) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i)
          scale[i] = row_scale[outer * 16 + 2 * i + half_id];
      }
#pragma unroll
      for (std::uint32_t inner = 0; inner < (kHeadMajor ? 2 : kRowBlocks);
           ++inner) {
        const std::uint32_t rb = kHeadMajor ? outer : inner;
        const std::uint32_t t = kHeadMajor ? inner : outer;
        const std::uint32_t dim_tile = wave + t * 8;
        v16h v_frag;
        if constexpr (kHeadMajor) {
          v_frag = values[t];
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i)
            o_acc[rb][t][i] *= scale[i];
        } else {
          v_frag = LoadFragment(&v_lds[(dim_tile * 16 + sub) * kVtStride]);
        }
        const v16h p_frag = LoadFragment(p_lds[rb * 16 + sub]);
        v8f next = Wmma(p_frag, v_frag, o_acc[rb][t]);
        // Like Flash-Next, sum a query's final partial tile over visible
        // keys only. WMMA can round differently when a zero probability
        // multiplies a populated future value instead of chunk padding.
        // Complete tiles keep the matrix-core path and its original order.
        if (key_start + 15 > start_pos + query_start) {
          v8f tail = o_acc[rb][t];
          // Keep the position difference uniform across the wave; only the
          // even/odd row owner varies between its two half-waves.
          const int relative_key =
              static_cast<int>(key_start) -
              static_cast<int>(start_pos + query_start + row_block_offset(rb));
#pragma unroll
          for (std::uint32_t key = 0; key < 16; ++key) {
            const float value = static_cast<float>(v_frag[key]);
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
              if (static_cast<int>(half_id) <
                      relative_key + 15 - static_cast<int>(2 * i) &&
                  static_cast<int>(half_id) >= relative_key +
                                                   static_cast<int>(key) -
                                                   static_cast<int>(2 * i)) {
                tail[i] =
                    fmaf(__half2float(p_lds[rb * 16 + 2 * i + half_id][key]),
                         value, tail[i]);
              }
            }
          }
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i)
            if (static_cast<int>(half_id) <
                relative_key + 15 - static_cast<int>(2 * i))
              next[i] = tail[i];
        }
        o_acc[rb][t] = next;
#if __clang_major__ >= 24
        // Bound overlapping LDS fragments in the unpacked tail. LLVM 24
        // otherwise spills them across the unrolled row/dimension tiles.
        if constexpr (!kHeadMajor)
          __builtin_amdgcn_sched_barrier(0);
#endif
      }
    }
  };

  uint4 keys[kKRegs];
  ValueFragment values[kValueFragments];
  if (key_begin < max_visible) {
    load_k(key_begin, keys);
    stage_k(keys);
  }
  SyncLds();
  for (std::uint32_t key = key_begin;; key += kKeys) {
    const bool live = key < max_visible;
    const bool next = live && max_visible - key > kKeys;
    if (live) {
      if (next)
        load_k(key + kKeys, keys);
      if constexpr (!kHeadMajor)
        load_v(key, values);
      score();
    }
    if (key != key_begin)
      accumulate(key - kKeys, values);
    if (!live)
      break;
    // Readers retire K, the previous P and V before reusing those panels.
    SyncLds();
    softmax(key);
    if constexpr (kHeadMajor)
      load_v(key, values);
    else
      stage_v(values);
    if (next)
      stage_k(keys);
    SyncLds();
  }
  if (tid < kRows * kSoftmaxLanes && tid % kSoftmaxLanes == 0) {
    row_max[tid / kSoftmaxLanes] = running_max;
    row_sum[tid / kSoftmaxLanes] = running_sum;
  }
  SyncLds();

  // --- epilogue ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
    const std::uint32_t query_head = row_block_head(rb);
    const std::uint32_t row_offset = row_block_offset(rb);
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        const std::uint32_t local_query = query_start + row_offset + row;
        if (local_query >= batch_size) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(local_query) * kAttnWidth) +
            (static_cast<std::size_t>(query_head) * kHeadDim) +
            (dim_tile * 16) + sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if (gate != nullptr && lse_out == nullptr) {
          const std::size_t gate_offset =
              gate_stride ? std::size_t{local_query} * gate_stride +
                                std::size_t{query_head} * (2 * kHeadDim) +
                                dim_tile * 16 + sub
                          : offset;
          value *= activation::SigmoidF(gate[gate_offset]);
        }
        out_context[offset] = value;
      }
    }
  }
  if (lse_out != nullptr && wave == 0) {
    for (std::uint32_t rg = lane; rg < kRows; rg += 32) {
      const std::uint32_t rb = rg / 16;
      const std::uint32_t local_query =
          query_start + row_block_offset(rb) + (rg % 16);
      if (local_query >= batch_size) {
        continue;
      }
      const float denominator = row_sum[rg];
      lse_out[(static_cast<std::size_t>(row_block_head(rb)) * batch_size) +
              local_query] =
          (denominator > 0.0F) ? (row_max[rg] + logf(denominator)) : -INFINITY;
    }
  }
}

namespace {
struct PagedPrefix {
  const __half *keys, *values;
  KvBlockTable pages;
  unsigned heads;
  template<bool key, unsigned channels>
  __device__ void Read(unsigned head, unsigned token, unsigned lane,
                       __half (&out)[channels]) const {
    const auto offset = (KvRowInLayer(pages, token) * heads + head) * kHeadDim +
                        channels * lane;
    __builtin_memcpy(out, (key ? keys : values) + offset, sizeof(out));
  }
};
}  // namespace
bool LaunchPagedWmmaAttention(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    KvBlockTable kv_table, float* out_context, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream, float* lse_out, std::uint32_t key_begin,
    bool skip_kv_write, std::span<float> packed_k_workspace,
    std::span<float> packed_v_workspace, std::size_t first_query) {
  const detail::AttentionSupportParams support_params{
      .batch_size = batch_size,
      .start_pos = start_pos,
      .max_context = max_context,
      .num_heads = num_heads,
      .num_kv_heads = num_kv_heads,
      .head_dim = head_dim,
      .has_k_cache_f16 = k_cache_f16 != nullptr,
      .has_v_cache_f16 = v_cache_f16 != nullptr,
  };
  if (!detail::IsTiledAttentionSupported(support_params) ||
      first_query >= batch_size || first_query % kPackedQueryRows != 0) {
    return false;
  }

  const auto kKvHeads = num_kv_heads, kGqa = num_heads / num_kv_heads;
  const auto kKvWidth = std::size_t{num_kv_heads} * kHeadDim;
  constexpr std::size_t block_size = 256;
  const std::size_t layer_cache_offset =
      KvLayerRow(kv_table, layer_idx, max_context) * kKvWidth;
  auto* layer_k = static_cast<__half*>(k_cache_f16) + layer_cache_offset;
  auto* layer_v = static_cast<__half*>(v_cache_f16) + layer_cache_offset;

  if (!skip_kv_write) {
    if (start_pos > 0 && k_cache != nullptr && v_cache != nullptr) {
      ConvertKvPrefix(k_cache, v_cache, k_cache_f16, v_cache_f16, kv_table,
                      layer_idx, start_pos, max_context, num_kv_heads, head_dim,
                      stream);
    }
    WritePagedKv(k, v, k_cache, v_cache, k_cache_f16, v_cache_f16, kv_table,
                 layer_idx, start_pos, nullptr, batch_size, max_context,
                 num_kv_heads, head_dim, stream);
  }

  const dim3 grid(
      static_cast<unsigned int>(
          (batch_size - first_query + kWmmaQueryRows - 1) / kWmmaQueryRows),
      kKvHeads * (kGqa / kWmmaHeads));
  const auto length = start_pos + static_cast<std::uint32_t>(batch_size);
  const std::size_t key_head_bytes =
      static_cast<std::size_t>(length) * kHeadDim * sizeof(__half);
  const std::size_t value_head_bytes =
      ((static_cast<std::size_t>(length) + 15u) & ~std::size_t{15}) * kHeadDim *
      sizeof(__half);
  const auto heads_per_group = static_cast<std::uint32_t>(std::min(
      {std::size_t{kKvHeads}, packed_k_workspace.size_bytes() / key_head_bytes,
       packed_v_workspace.size_bytes() / value_head_bytes}));
  // Copying the prefix pays off only for large chunks. Small prefill tails
  // and speculative commit replays retain the canonical cache directly.
  // Reuse the same workspace for bounded groups at depths where all four
  // heads no longer fit; every head keeps its original key order.
  if (batch_size >= 1024 && heads_per_group != 0 && key_begin < length &&
      key_begin % kWmmaKeys == 0) {
    auto* packed_k = reinterpret_cast<__half*>(packed_k_workspace.data());
    auto* packed_v = reinterpret_cast<__half*>(packed_v_workspace.data());
    for (std::uint32_t first = 0; first < kKvHeads; first += heads_per_group) {
      const auto heads = std::min(heads_per_group, kKvHeads - first);
      const std::size_t query_offset =
          static_cast<std::size_t>(first) * kGqa * kHeadDim;
      kv::PackHeadTiles<kHeadDim>
          <<<dim3(heads, (length + 15u) / 16u), block_size, 0, stream>>>(
              PagedPrefix{layer_k + first * kHeadDim,
                          layer_v + first * kHeadDim, kv_table, num_kv_heads},
              packed_k, packed_v, length);
      const dim3 group_grid(
          (batch_size - first_query + kPackedQueryRows - 1) / kPackedQueryRows,
          heads * (kGqa / kWmmaHeads));
      WmmaCausalAttention<kPackedQueryRows, kWmmaKeys, true>
          <<<group_grid, block_size, 0, stream>>>(
              q + query_offset, gate ? gate + query_offset : nullptr, packed_k,
              packed_v, KvBlockTable{}, out_context + query_offset, start_pos,
              batch_size,
              lse_out ? lse_out + first * kGqa * batch_size : nullptr,
              key_begin, static_cast<std::uint32_t>(first_query), num_kv_heads,
              kGqa, 0);
    }
    return true;
  }
  WmmaCausalAttention<kWmmaQueryRows, kWmmaKeys>
      <<<grid, block_size, 0, stream>>>(
          q, gate, layer_k, layer_v, kv_table, out_context, start_pos,
          batch_size, lse_out, key_begin,
          static_cast<std::uint32_t>(first_query), num_kv_heads, kGqa, 0);
  return true;
}

bool attention::LaunchDenseRows(const float* q, const float* gate,
                                unsigned gate_stride, const __half* k,
                                const __half* v, KvBlockTable pages, float* out,
                                unsigned pos, unsigned rows, unsigned heads,
                                unsigned kv_heads, unsigned first_query,
                                hipStream_t stream) {
  if (!kv_heads || !heads || heads % (2ULL * kv_heads) || first_query >= rows)
    return false;
  gufo::hip::WmmaCausalAttention<kWmmaQueryRows, kWmmaKeys>
      <<<dim3((rows - first_query + kWmmaQueryRows - 1) / kWmmaQueryRows,
              heads / 2),
         256, 0, stream>>>(q, gate, k, v, pages, out, pos, rows, nullptr, 0,
                           first_query, kv_heads, heads / kv_heads,
                           gate_stride);
  return hipGetLastError() == hipSuccess;
}

void attention::PrepareDenseRows() {
  hipFuncAttributes attributes{};
  HIP_CHECK(hipFuncGetAttributes(
      &attributes,
      reinterpret_cast<const void*>(
          gufo::hip::WmmaCausalAttention<kWmmaQueryRows, kWmmaKeys>)));
}

void LaunchPackedHeadsAttention(const float* q, const float* gate,
                                const void* packed_k, const void* packed_v,
                                float* out_context, std::uint32_t start_pos,
                                std::size_t batch_size,
                                std::uint32_t first_head, std::uint32_t heads,
                                std::size_t first_query, unsigned num_kv_heads,
                                unsigned kGqa, hipStream_t stream) {
  const std::size_t query_offset =
      static_cast<std::size_t>(first_head) * kGqa * kHeadDim;
  const dim3 grid(
      static_cast<unsigned int>(
          (batch_size - first_query + kPackedQueryRows - 1) / kPackedQueryRows),
      heads * (kGqa / kWmmaHeads));
  WmmaCausalAttention<kPackedQueryRows, kWmmaKeys, true>
      <<<grid, 256, 0, stream>>>(
          q + query_offset, gate ? gate + query_offset : nullptr,
          static_cast<const __half*>(packed_k),
          static_cast<const __half*>(packed_v), KvBlockTable{},
          out_context + query_offset, start_pos, batch_size, nullptr, 0,
          static_cast<std::uint32_t>(first_query), num_kv_heads, kGqa, 0);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
