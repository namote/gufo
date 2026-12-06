#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/kernels/rocm/attention/kv_value.hpp"
#include "src/kernels/rocm/attention/paged.hpp"
#include "src/kernels/rocm/attention/paged_shape.hpp"
#include "src/kernels/rocm/attention/per_query.hpp"
#include "src/kernels/rocm/attention/split_half.hpp"
#include "src/kernels/rocm/attention/split_wave64.hpp"

namespace gufo::hip {

namespace {
__global__ void WriteRows(const float* k, const float* v, float* kc, float* vc,
                          __half* kh, __half* vh, KvBlockTable table,
                          unsigned layer, unsigned start,
                          const unsigned* device_pos, unsigned capacity,
                          unsigned heads, unsigned width) {
  const unsigned row = blockIdx.y,
                 pos = (device_pos ? *device_pos : start) + row;
  const auto kv_width = std::size_t{heads} * width;
  const auto at = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (at >= kv_width)
    return;
  const auto src = row * kv_width + at,
             half = (KvTokenRow(table, layer, capacity, pos) * kv_width) + at;
  const auto plain =
      ((std::size_t{layer} * heads + at / width) * capacity + pos) * width +
      at % width;
  if (kc)
    kc[plain] = k[src];
  if (vc)
    vc[plain] = v[src];
  if (kh)
    kh[half] = __float2half_rn(k[src]);
  if (vh)
    vh[half] = __float2half_rn(v[src]);
}
template<class Storage>
struct CacheRows {
  const float* q;
  const float* gate;
  const Storage *keys, *values;
  float* output;
  hip_bfloat16* narrow;
  float* lse;
  KvBlockTable table;
  unsigned layer, start, capacity, heads, kv_heads, width, key_begin, rows;
  const unsigned* device_pos;
  struct Row {
    const CacheRows& map;
    unsigned token, head, pos;
    std::size_t input;
    float scale;
    __device__ int Begin() const { return map.key_begin; }
    __device__ int End() const { return pos + 1; }
    __device__ float Query(int d) const { return map.q[input + d]; }
    __device__ float Read(const Storage* plane, int p, int d) const {
      const auto h = head / (map.heads / map.kv_heads);
      if constexpr (std::is_same_v<Storage, float>)
        return plane
            [((std::size_t{map.layer} * map.kv_heads + h) * map.capacity + p) *
                 map.width +
             d];
      else
        return attention::ReadKv<attention::KvFormat::kFp16>(
            plane[(KvTokenRow(map.table, map.layer, map.capacity, p) *
                       map.kv_heads +
                   h) *
                      map.width +
                  d]);
    }
    __device__ float Key(int p, int d) const { return Read(map.keys, p, d); }
    __device__ float Value(int p, int d) const {
      return Read(map.values, p, d);
    }
    __device__ float Score(float dot, int) const { return dot * scale; }
    __device__ void Store(int d, float sum, float maximum, float weight) const {
      float value = weight > 0 ? sum / weight : 0.F;
      if (map.lse) {
        if (!d)
          map.lse[std::size_t{head} * map.rows + token] =
              maximum + logf(weight);
      } else if (map.gate)
        value *= 1.F / (1.F + expf(-map.gate[input + d]));
      map.output[input + d] = value;
      if (map.narrow)
        map.narrow[input + d] = hip_bfloat16(value);
    }
  };
  __device__ Row operator()(unsigned token, unsigned head, unsigned) const {
    return {*this,
            token,
            head,
            (device_pos ? *device_pos : start) + token,
            (std::size_t{token} * heads + head) * width,
            rsqrtf(float(width))};
  }
};
void QueryRows(const float* q, const float* gate, const float* kc,
               const float* vc, const void* kh, const void* vh,
               KvBlockTable table, float* out, unsigned layer, unsigned start,
               const unsigned* pos, unsigned rows, unsigned capacity,
               unsigned heads, unsigned kv_heads, unsigned width,
               hipStream_t stream, void* narrow = nullptr, float* lse = nullptr,
               unsigned key_begin = 0) {
  auto run = [&]<class T>(const T* k, const T* v) {
    CacheRows<T> map{q,        gate,     k,
                     v,        out,      static_cast<hip_bfloat16*>(narrow),
                     lse,      table,    layer,
                     start,    capacity, heads,
                     kv_heads, width,    key_begin,
                     rows,     pos};
    if (width == 256)
      attention::LaunchPerQuery<256>(map, rows, heads, 1, stream);
    else if (width == 128)
      attention::LaunchPerQuery<128>(map, rows, heads, 1, stream);
    else if (width == 64)
      attention::LaunchPerQuery<64>(map, rows, heads, 1, stream);
    else
      attention::LaunchPerQuery<0>(map, rows, heads, 1, stream, width);
  };
  if (kc && vc)
    run(kc, vc);
  else
    run(static_cast<const __half*>(kh), static_cast<const __half*>(vh));
}
}  // namespace
void WritePagedKv(const float* k, const float* v, float* kc, float* vc,
                  void* kh, void* vh, KvBlockTable table, unsigned layer,
                  unsigned start, const unsigned* device_pos, unsigned rows,
                  unsigned capacity, unsigned heads, unsigned width,
                  hipStream_t stream) {
  const auto blocks = (std::size_t{heads} * width + 255) / 256;
  if (blocks && rows)
    WriteRows<<<dim3(blocks, rows), 256, 0, stream>>>(
        k, v, kc, vc, static_cast<__half*>(kh), static_cast<__half*>(vh), table,
        layer, start, device_pos, capacity, heads, width);
}
__launch_bounds__(32) __global__ void DecodeSplitKAttentionPartialsKernel(
    const float* __restrict__ q, const float* __restrict__ k_cache,
    const float* __restrict__ v_cache, float* __restrict__ scratch,
    std::uint32_t layer_idx, std::uint32_t pos, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads,
    std::uint32_t split_count) {
  constexpr std::uint32_t head_dim = 256;
  constexpr std::uint32_t vector_width = head_dim / 4;
  constexpr std::uint32_t vectors_per_lane = vector_width / 32;

  const std::size_t row = blockIdx.y;
  q += row * num_heads * head_dim;
  scratch += row * num_heads * detail::kSplitKDecodeAttentionMaxSplits *
             (head_dim + 2);
  pos += blockIdx.y;

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t lane = threadIdx.x;
  if (head >= num_heads || split >= split_count || lane >= 32) {
    return;
  }

  const std::uint32_t group_size = num_heads / num_kv_heads;
  const std::uint32_t kv_head = head / group_size;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t cache_head_offset =
      ((static_cast<std::size_t>(layer_idx) * num_kv_heads + kv_head) *
       max_context * head_dim);
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const std::size_t partition_length =
      (sequence_length + split_count - 1) / split_count;
  const std::size_t partition_begin =
      static_cast<std::size_t>(split) * partition_length;
  const std::size_t partition_end =
      min(partition_begin + partition_length, sequence_length);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  float4 query_values[vectors_per_lane];
  float4 output_values[vectors_per_lane] = {};
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    query_values[vector] = query[lane + (vector * 32)];
  }

  float running_max = -INFINITY;
  float running_sum = 0.0F;
  for (std::size_t position = partition_begin; position < partition_end;
       ++position) {
    const auto* key = reinterpret_cast<const float4*>(
        k_cache + cache_head_offset + (position * head_dim));
    float score = 0.0F;
#pragma unroll
    for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
      const float4 query_value = query_values[vector];
      const float4 key_value = key[lane + (vector * 32)];
      score += (query_value.x * key_value.x) + (query_value.y * key_value.y) +
               (query_value.z * key_value.z) + (query_value.w * key_value.w);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      score += __shfl_down(score, offset);
    }
    score = __shfl(score, 0) * scale;

    const float new_max = fmaxf(running_max, score);
    const float previous_scale = expf(running_max - new_max);
    const float value_scale = expf(score - new_max);
    running_sum = (running_sum * previous_scale) + value_scale;
    running_max = new_max;

    const auto* value = reinterpret_cast<const float4*>(
        v_cache + cache_head_offset + (position * head_dim));
#pragma unroll
    for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
      const float4 value_data = value[lane + (vector * 32)];
      float4& output = output_values[vector];
      output.x = (output.x * previous_scale) + (value_data.x * value_scale);
      output.y = (output.y * previous_scale) + (value_data.y * value_scale);
      output.z = (output.z * previous_scale) + (value_data.z * value_scale);
      output.w = (output.w * previous_scale) + (value_data.w * value_scale);
    }
  }

  constexpr std::size_t max_splits = detail::kSplitKDecodeAttentionMaxSplits;
  const std::size_t partition_index =
      (static_cast<std::size_t>(head) * max_splits) + split;
  if (lane == 0) {
    scratch[(partition_index * 2) + 0] = running_max;
    scratch[(partition_index * 2) + 1] = running_sum;
  }
  const std::size_t stats_elements =
      static_cast<std::size_t>(num_heads) * max_splits * 2;
  auto* partial_outputs = reinterpret_cast<float4*>(scratch + stats_elements);
  auto* partial_output = partial_outputs + (partition_index * vector_width);
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    partial_output[lane + (vector * 32)] = output_values[vector];
  }
}

template<bool ShareKv = false, unsigned Lanes = 32>
__launch_bounds__(ShareKv ? 6 * Lanes : 32) __global__
    void DecodeSplitKAttentionHalfPartialsKernel(
        const float* __restrict__ q, const __half* __restrict__ k_cache,
        const __half* __restrict__ v_cache, KvBlockTable kv_table,
        float* __restrict__ scratch, std::uint32_t layer_idx, std::uint32_t pos,
        std::uint32_t max_context, std::uint32_t num_heads,
        std::uint32_t num_kv_heads, std::uint32_t split_count) {
  static_assert(Lanes == 32 || (ShareKv && Lanes == 16));
  // Per-head arithmetic is shared with the wave64 verification kernel.
  using Head = detail::SplitKAttentionHead<Lanes, false>;
  constexpr std::uint32_t head_dim = Head::kHeadDim;

  const std::size_t row = blockIdx.y;
  q += row * num_heads * head_dim;
  scratch += row * num_heads * detail::kSplitKDecodeAttentionMaxSplits *
             (head_dim + 2);
  pos += blockIdx.y;

  constexpr std::uint32_t heads_per_block = ShareKv ? 6 : 1;
  const std::uint32_t head = blockIdx.x * heads_per_block + threadIdx.x / Lanes;
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t lane = threadIdx.x % Lanes;
  if (head >= num_heads || split >= split_count) {
    return;
  }

  const std::uint32_t group_size = num_heads / num_kv_heads;
  const std::uint32_t kv_head = head / group_size;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t cache_head_offset =
      static_cast<std::size_t>(kv_head) * head_dim;
  const auto [partition_begin, partition_end] =
      detail::SplitKDecodePartition(pos, split, split_count);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  Head state;
  state.LoadQuery(query, lane);
  const auto accumulate = [&](const __half* key, const __half* value) {
    // Shuffle tree over this head's lanes. With two 16-lane heads per wave,
    // Partial already summed the original offset-16 pair, so the tree
    // continues from that stage down.
    float score = state.Partial(key, lane);
#pragma unroll
    for (int offset = Lanes / 2; offset > 0; offset /= 2) {
      score += __shfl_down(score, offset, Lanes);
    }
    state.Accumulate(__shfl(score, 0, Lanes) * scale, value, lane);
  };
  if constexpr (ShareKv) {
    // Six query heads share each KV head. Stage the encoded KV once without
    // changing any head's score, softmax or value accumulation order.
    constexpr unsigned tile = 4;
    __shared__ __align__(16) __half keys[tile][head_dim];
    __shared__ __align__(16) __half values[tile][head_dim];
    for (std::size_t begin = partition_begin; begin < partition_end;
         begin += tile) {
      const unsigned count =
          static_cast<unsigned>(min(std::size_t{tile}, partition_end - begin));
      for (unsigned vector = threadIdx.x; vector < count * 32;
           vector += heads_per_block * Lanes) {
        const unsigned token = vector / 32;
        const unsigned dim = (vector % 32) * 8;
        const std::size_t offset =
            cache_head_offset +
            KvTokenRow(kv_table, layer_idx, max_context, begin + token) *
                kv_width +
            dim;
        *reinterpret_cast<uint4*>(keys[token] + dim) =
            *reinterpret_cast<const uint4*>(k_cache + offset);
        *reinterpret_cast<uint4*>(values[token] + dim) =
            *reinterpret_cast<const uint4*>(v_cache + offset);
      }
      __syncthreads();
#pragma unroll 1
      for (unsigned token = 0; token < count; ++token) {
        accumulate(keys[token], values[token]);
      }
      __syncthreads();
    }
  } else {
    for (std::size_t position = partition_begin; position < partition_end;
         ++position) {
      const std::size_t offset =
          cache_head_offset +
          KvTokenRow(kv_table, layer_idx, max_context, position) * kv_width;
      accumulate(k_cache + offset, v_cache + offset);
    }
  }
  state.Store(scratch, num_heads, head, split, lane);
}

__launch_bounds__(32) __global__
    void DecodeSplitKAttentionReduceKernel(const float* __restrict__ gate,
                                           const float* __restrict__ scratch,
                                           float* __restrict__ out_context,
                                           std::uint32_t num_heads,
                                           std::uint32_t split_count) {
  constexpr std::uint32_t head_dim = 256;
  constexpr std::uint32_t vector_width = head_dim / 4;
  constexpr std::uint32_t vectors_per_lane = vector_width / 32;
  constexpr std::size_t max_splits = detail::kSplitKDecodeAttentionMaxSplits;

  const std::size_t row = blockIdx.y;
  if (gate != nullptr)
    gate += row * num_heads * head_dim;
  out_context += row * num_heads * head_dim;
  scratch += row * num_heads * max_splits * (head_dim + 2);

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t lane = threadIdx.x;
  if (head >= num_heads || lane >= 32) {
    return;
  }

  const std::size_t head_partition_offset =
      static_cast<std::size_t>(head) * max_splits;
  float global_max = -INFINITY;
  for (std::uint32_t split = 0; split < split_count; ++split) {
    global_max =
        fmaxf(global_max, scratch[((head_partition_offset + split) * 2) + 0]);
  }

  const std::size_t stats_elements =
      static_cast<std::size_t>(num_heads) * max_splits * 2;
  const auto* partial_outputs =
      reinterpret_cast<const float4*>(scratch + stats_elements);
  auto* output = reinterpret_cast<float4*>(
      out_context + (static_cast<std::size_t>(head) * head_dim));
  const auto* gate_values =
      gate == nullptr ? nullptr
                      : reinterpret_cast<const float4*>(
                            gate + (static_cast<std::size_t>(head) * head_dim));
  // Each output vector and the denominator visit partitions in the same
  // order. Share their scale instead of recomputing its exponential.
  float global_sum = 0.0F;
  float4 results[vectors_per_lane]{};
  for (std::uint32_t split = 0; split < split_count; ++split) {
    const std::size_t partition_index = head_partition_offset + split;
    const float partition_scale =
        expf(scratch[partition_index * 2] - global_max);
    global_sum += scratch[partition_index * 2 + 1] * partition_scale;
#pragma unroll
    for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
      const float4 partial = partial_outputs[(partition_index * vector_width) +
                                             lane + (vector * 32)];
      auto& result = results[vector];
      result.x += partial.x * partition_scale;
      result.y += partial.y * partition_scale;
      result.z += partial.z * partition_scale;
      result.w += partial.w * partition_scale;
    }
  }
  const float inverse_sum = 1.0F / global_sum;

#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    auto result = results[vector];
    result.x *= inverse_sum;
    result.y *= inverse_sum;
    result.z *= inverse_sum;
    result.w *= inverse_sum;
    if (gate_values != nullptr) {
      const float4 gate_value = gate_values[lane + (vector * 32)];
      result.x *= 1.0F / (1.0F + expf(-gate_value.x));
      result.y *= 1.0F / (1.0F + expf(-gate_value.y));
      result.z *= 1.0F / (1.0F + expf(-gate_value.z));
      result.w *= 1.0F / (1.0F + expf(-gate_value.w));
    }
    output[lane + (vector * 32)] = result;
  }
}

static void LaunchSplitKAttentionHalfPartials(
    const float* q, const __half* k_cache, const __half* v_cache,
    KvBlockTable kv_table, float* scratch, std::uint32_t layer_idx,
    std::uint32_t start_pos, unsigned rows, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t splits,
    hipStream_t stream) {
  // Share each KV tile across its six query heads in both scalar decoding
  // and verification. Rows retain independent causal endpoints and scratch.
  if (num_heads == 6 * num_kv_heads &&
      static_cast<std::size_t>(start_pos) + 1 >= 512) {
    if (rows > 1 && num_kv_heads % 2 == 0) {
      // Three wave64 per pair of KV heads; same arithmetic and scratch.
      detail::LaunchVerifySplitKAttentionHalfPartialsWave64(
          q, k_cache, v_cache, kv_table, scratch, layer_idx, start_pos, rows,
          max_context, num_heads, num_kv_heads, splits, stream);
    } else if (rows > 1) {
      DecodeSplitKAttentionHalfPartialsKernel<true, 16>
          <<<dim3(num_kv_heads, rows, splits), 96, 0, stream>>>(
              q, k_cache, v_cache, kv_table, scratch, layer_idx, start_pos,
              max_context, num_heads, num_kv_heads, splits);
    } else {
      DecodeSplitKAttentionHalfPartialsKernel<true>
          <<<dim3(num_kv_heads, rows, splits), 192, 0, stream>>>(
              q, k_cache, v_cache, kv_table, scratch, layer_idx, start_pos,
              max_context, num_heads, num_kv_heads, splits);
    }
  } else {
    DecodeSplitKAttentionHalfPartialsKernel<>
        <<<dim3(num_heads, rows, splits), 32, 0, stream>>>(
            q, k_cache, v_cache, kv_table, scratch, layer_idx, start_pos,
            max_context, num_heads, num_kv_heads, splits);
  }
}

void LaunchAttention(const float* q, const float* k, const float* v,
                     const float* gate, float* k_cache, float* v_cache,
                     void* k_cache_f16, void* v_cache_f16,
                     KvBlockTable kv_table, float* out_context,
                     std::uint32_t layer_idx, std::uint32_t pos,
                     std::uint32_t max_context, std::uint32_t num_heads,
                     std::uint32_t num_kv_heads, std::uint32_t head_dim,
                     hipStream_t stream, float* split_k_scratch,
                     bool skip_kv_write) {
  // 1. Write K and V into every non-null selected KV representation across all
  // num_kv_heads. May be skipped when a fused kernel already wrote the cache
  // (opt-c010-qk-rope-kv).
  if (!skip_kv_write) {
    WritePagedKv(k, v, k_cache, v_cache, k_cache_f16, v_cache_f16, kv_table,
                 layer_idx, pos, nullptr, 1, max_context, num_kv_heads,
                 head_dim, stream);
  }

  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const bool split_k_supported = detail::IsSplitKDecodeAttentionSupported(
      sequence_length, num_heads, num_kv_heads, head_dim);
  if (split_k_supported && split_k_scratch != nullptr) {
    const std::uint32_t split_count =
        detail::SelectDecodeAttentionSplitCount(sequence_length);
    const dim3 partial_grid(num_heads, 1, split_count);
    if (k_cache != nullptr && v_cache != nullptr) {
      detail::EmitAttentionDispatch("decode_split_k_fp32", "");
      DecodeSplitKAttentionPartialsKernel<<<partial_grid, 32, 0, stream>>>(
          q, k_cache, v_cache, split_k_scratch, layer_idx, pos, max_context,
          num_heads, num_kv_heads, split_count);
    } else {
      detail::EmitAttentionDispatch("decode_split_k_fp16", "");
      LaunchSplitKAttentionHalfPartials(
          q, static_cast<const __half*>(k_cache_f16),
          static_cast<const __half*>(v_cache_f16), kv_table, split_k_scratch,
          layer_idx, pos, 1, max_context, num_heads, num_kv_heads, split_count,
          stream);
    }
    DecodeSplitKAttentionReduceKernel<<<num_heads, 32, 0, stream>>>(
        gate, split_k_scratch, out_context, num_heads, split_count);
  } else {
    const bool fp32 = k_cache && v_cache;
    detail::EmitAttentionDispatch(
        fp32 ? "decode_online_fp32" : "decode_online_fp16",
        split_k_supported
            ? (fp32 ? "decode_split_k_fp32: missing_scratch"
                    : "decode_split_k_fp16: missing_scratch")
            : (fp32 ? "decode_split_k_fp32: unsupported shape or depth"
                    : "decode_split_k_fp16: unsupported shape or depth"));
    QueryRows(q, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, kv_table,
              out_context, layer_idx, pos, nullptr, 1, max_context, num_heads,
              num_kv_heads, head_dim, stream);
  }
}

void LaunchCausalDecodeAttention(
    const float* q, const float* gate, float* k_cache, float* v_cache,
    void* k_cache_f16, void* v_cache_f16, KvBlockTable kv_table,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t batch_size, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, hipStream_t stream,
    std::span<float> scratch) {
  const std::size_t row_scratch =
      detail::DecodeAttentionScratchElements(num_heads, head_dim);
  float* const split_k_scratch =
      scratch.size() >= row_scratch ? scratch.data() : nullptr;
  if (batch_size > 1 && scratch.size() / batch_size >= row_scratch &&
      split_k_scratch != nullptr &&
      detail::IsSplitKDecodeAttentionSupported(
          static_cast<std::size_t>(start_pos) + 1, num_heads, num_kv_heads,
          head_dim)) {
    const auto splits = detail::SelectDecodeAttentionSplitCount(
        static_cast<std::size_t>(start_pos) + 1);
    // Keep a partition's KV resident while visiting every query row. With the
    // row as the slow grid dimension, each row rereads the entire long cache.
    const dim3 grid(num_heads, static_cast<unsigned>(batch_size), splits);
    if (k_cache != nullptr && v_cache != nullptr) {
      DecodeSplitKAttentionPartialsKernel<<<grid, 32, 0, stream>>>(
          q, k_cache, v_cache, split_k_scratch, layer_idx, start_pos,
          max_context, num_heads, num_kv_heads, splits);
    } else {
      LaunchSplitKAttentionHalfPartials(
          q, static_cast<const __half*>(k_cache_f16),
          static_cast<const __half*>(v_cache_f16), kv_table, split_k_scratch,
          layer_idx, start_pos, static_cast<unsigned>(batch_size), max_context,
          num_heads, num_kv_heads, splits, stream);
    }
    DecodeSplitKAttentionReduceKernel<<<
        dim3(num_heads, static_cast<unsigned>(batch_size)), 32, 0, stream>>>(
        gate, split_k_scratch, out_context, num_heads, splits);
    return;
  }
  // Each query keeps the scalar decode reduction and its own causal endpoint.
  // Without split-K scratch, online attention batches any causal depth.
  // Crossing the split-K threshold retains the per-row route when scratch
  // is available but insufficient to hold all query rows.
  if (batch_size > 1 && head_dim == 256 && num_kv_heads > 0 &&
      num_heads % num_kv_heads == 0 &&
      (split_k_scratch == nullptr ||
       static_cast<std::size_t>(start_pos) + batch_size <
           detail::kSplitKDecodeAttentionMinContext)) {
    QueryRows(q, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, kv_table,
              out_context, layer_idx, start_pos, nullptr, batch_size,
              max_context, num_heads, num_kv_heads, head_dim, stream);
    return;
  }
  const std::size_t width = static_cast<std::size_t>(num_heads) * head_dim;
  for (std::size_t row = 0; row < batch_size; ++row) {
    LaunchAttention(
        q + row * width, nullptr, nullptr,
        gate == nullptr ? nullptr : gate + row * width, k_cache, v_cache,
        k_cache_f16, v_cache_f16, kv_table, out_context + row * width,
        layer_idx, start_pos + static_cast<std::uint32_t>(row), max_context,
        num_heads, num_kv_heads, head_dim, stream, split_k_scratch, true);
  }
}

void LaunchAttention(const float* q, const float* k, const float* v,
                     const float* gate, float* k_cache, float* v_cache,
                     void* k_cache_f16, void* v_cache_f16,
                     KvBlockTable kv_table, float* out_context,
                     std::uint32_t layer_idx, const std::uint32_t* d_pos,
                     std::uint32_t max_context, std::uint32_t num_heads,
                     std::uint32_t num_kv_heads, std::uint32_t head_dim,
                     hipStream_t stream, bool skip_kv_write) {
  if (!skip_kv_write)
    WritePagedKv(k, v, k_cache, v_cache, k_cache_f16, v_cache_f16, kv_table,
                 layer_idx, 0, d_pos, 1, max_context, num_kv_heads, head_dim,
                 stream);
  detail::EmitAttentionDispatch(k_cache && v_cache ? "decode_online_fp32_graph"
                                                   : "decode_online_fp16_graph",
                                "");
  QueryRows(q, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, kv_table,
            out_context, layer_idx, 0, d_pos, 1, max_context, num_heads,
            num_kv_heads, head_dim, stream);
}
void LaunchBatchedAttention(const float* q, const float* k, const float* v,
                            const float* gate, float* k_cache, float* v_cache,
                            void* k_cache_f16, void* v_cache_f16,
                            KvBlockTable kv_table, float* out_context,
                            std::uint32_t layer_idx, std::uint32_t start_pos,
                            std::size_t batch_size, std::uint32_t max_context,
                            std::uint32_t num_heads, std::uint32_t num_kv_heads,
                            std::uint32_t head_dim, hipStream_t stream,
                            bool skip_kv_write, void* out_context_bf16) {
  if (!skip_kv_write)
    WritePagedKv(k, v, k_cache, v_cache, k_cache_f16, v_cache_f16, kv_table,
                 layer_idx, start_pos, nullptr, batch_size, max_context,
                 num_kv_heads, head_dim, stream);
  QueryRows(q, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, kv_table,
            out_context, layer_idx, start_pos, nullptr, batch_size, max_context,
            num_heads, num_kv_heads, head_dim, stream, out_context_bf16);
}
__global__ void SyncTiledAttentionKvPrefixKernel(
    const float* __restrict__ k_cache, const float* __restrict__ v_cache,
    __half* __restrict__ k_cache_f16, __half* __restrict__ v_cache_f16,
    KvBlockTable kv_table, std::uint32_t layer_idx, std::uint32_t prefix_length,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim) {
  const std::size_t pos = blockIdx.y;
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  if (pos >= prefix_length || index >= kv_width) {
    return;
  }
  const std::size_t kv_head = index / head_dim;
  const std::size_t dimension = index % head_dim;
  const std::size_t f32_cache_offset =
      (((static_cast<std::size_t>(layer_idx) * num_kv_heads + kv_head) *
            max_context +
        pos) *
       head_dim) +
      dimension;
  const std::size_t f16_cache_offset =
      (KvTokenRow(kv_table, layer_idx, max_context, pos) * kv_width) + index;
  k_cache_f16[f16_cache_offset] = __float2half_rn(k_cache[f32_cache_offset]);
  v_cache_f16[f16_cache_offset] = __float2half_rn(v_cache[f32_cache_offset]);
}

bool LaunchBatchedAttentionTile(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    KvBlockTable kv_table, float* out_context, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream, float* lse_out, std::uint32_t key_begin,
    bool skip_kv_write) {
  if (!detail::IsTiledAttentionSupported(
          {batch_size, start_pos, max_context, num_heads, num_kv_heads,
           head_dim, k_cache_f16 != nullptr, v_cache_f16 != nullptr}))
    return false;
  if (!skip_kv_write) {
    if (start_pos && k_cache && v_cache)
      SyncTiledAttentionKvPrefixKernel<<<
          dim3((std::size_t{num_kv_heads} * head_dim + 255) / 256, start_pos),
          256, 0, stream>>>(k_cache, v_cache, static_cast<__half*>(k_cache_f16),
                            static_cast<__half*>(v_cache_f16), kv_table,
                            layer_idx, start_pos, max_context, num_kv_heads,
                            head_dim);
    WritePagedKv(k, v, k_cache, v_cache, k_cache_f16, v_cache_f16, kv_table,
                 layer_idx, start_pos, nullptr, batch_size, max_context,
                 num_kv_heads, head_dim, stream);
  }
  QueryRows(q, gate, nullptr, nullptr, k_cache_f16, v_cache_f16, kv_table,
            out_context, layer_idx, start_pos, nullptr, batch_size, max_context,
            num_heads, num_kv_heads, head_dim, stream, nullptr, lse_out,
            key_begin);
  return true;
}
}  // namespace gufo::hip
#endif
