#include "src/kernels/rocm/attention/rotary_phase.hpp"
#include "src/kernels/rocm/kv/cell.hpp"
#include "src/kernels/rocm/kv/kvarn_view.hpp"
#include "src/kernels/rocm/kv/store.hpp"
#include "src/kernels/rocm/norm/rms.hpp"

namespace gufo::hip {
namespace {
struct CachePlanes {
  float *keys, *values;
  __half *half_keys, *half_values;
  KvBlockTable pages;
  unsigned layer, capacity, heads, width;

  __device__ std::size_t HeadIndex(unsigned pos, unsigned head) const {
    return ((std::size_t{layer} * heads + head) * capacity + pos) * width;
  }
  __device__ std::size_t RowIndex(unsigned row, unsigned head) const {
    return (KvTokenRow(pages, layer, capacity, row) * heads + head) * width;
  }
  __device__ void Store(bool key, std::size_t plain, std::size_t half,
                        float value) const {
    if (auto* p = key ? keys : values)
      p[plain] = value;
    if (auto* p = key ? half_keys : half_values)
      p[half] = __float2half_rn(value);
  }
};

__global__ void WriteRows(CachePlanes dst, const float* k, const float* v,
                          unsigned start, const unsigned* device_pos,
                          bool prefix, bool sink_ring) {
  const unsigned t = blockIdx.x, pos = (device_pos ? *device_pos : start) + t;
  const std::size_t i = std::size_t{blockIdx.y} * blockDim.x + threadIdx.x;
  const auto stride = std::size_t{dst.heads} * dst.width;
  if (i >= stride)
    return;
  const auto head = i / dst.width, channel = i % dst.width;
  const auto plain = dst.HeadIndex(pos, head) + channel;
  const auto half =
      dst.RowIndex(sink_ring ? attention::KvarnPlaneRow(pos) : pos, head) +
      channel;
  const auto source = prefix ? plain : t * stride + i;
  if (k)
    dst.Store(true, plain, half, k[source]);
  if (v)
    dst.Store(false, plain, half, v[source]);
}

void CopyRows(CachePlanes planes, const float* k, const float* v,
              unsigned start, const unsigned* device_pos, unsigned rows,
              bool prefix, bool sink_ring, hipStream_t stream) {
  const auto blocks = (std::size_t{planes.heads} * planes.width + 255) / 256;
  if (blocks && rows)
    WriteRows<<<dim3(rows, blocks), 256, 0, stream>>>(
        planes, k, v, start, device_pos, prefix, sink_ring);
}

struct NormRopeRows {
  const float *q, *k, *v, *q_gamma, *k_gamma;
  float *q_out, *k_out;
  unsigned heads, k_stride, v_stride, start, rotary_dim;
  const unsigned* device_pos;
  float theta, eps;
  const attention::DeviceRope* rope;
  bool ring;
};
// One block owns the normalized head. Finish reading the whole input before
// writing to q_out/k_out, which may alias their input during graph replay.
__launch_bounds__(256, 4) __global__
    void NormRopeStore(NormRopeRows rows, CachePlanes dst) {
  const unsigned token = blockIdx.y, tid = threadIdx.x, width = dst.width;
  const bool query = blockIdx.x < rows.heads;
  const unsigned head = query ? blockIdx.x : blockIdx.x - rows.heads;
  const auto offset =
      std::size_t{token} *
          (query ? std::size_t{rows.heads} * width : rows.k_stride) +
      head * width;
  const float* input = (query ? rows.q : rows.k) + offset;
  const float* gamma = query ? rows.q_gamma : rows.k_gamma;
  float* output = query ? rows.q_out : rows.k_out;
  if (output)
    output += offset;
  float square = 0;
  for (unsigned d = tid; d < width; d += blockDim.x)
    square += input[d] * input[d];
  __shared__ float waves[8];
  const float scale = norm::InverseRms(square, width, rows.eps, waves);
  const auto pos = (rows.device_pos ? *rows.device_pos : rows.start) + token;
  const auto plain = dst.HeadIndex(pos, head);
  const auto packed =
      query ? 0 : dst.RowIndex(rows.ring ? pos % dst.capacity : pos, head);
  auto normalized = [&](unsigned d) {
    return (input[d] * scale) * (gamma ? gamma[d] : 1.F);
  };
  auto write = [&](unsigned d, float value) {
    if (output)
      output[d] = value;
    if (!query)
      dst.Store(true, plain + d, packed + d, value);
  };
  const unsigned half = rows.rotary_dim / 2;
  for (unsigned d = tid; d < half; d += blockDim.x) {
    const float a = normalized(d), b = normalized(d + half);
    const auto phase =
        attention::HeadPhase(rows.theta, rows.rotary_dim, d, pos, rows.rope);
    const auto pair = phase.Rotate(a, b);
    write(d, pair.x);
    write(d + half, pair.y);
  }
  for (unsigned d = rows.rotary_dim + tid; d < width; d += blockDim.x)
    write(d, normalized(d));
  if (!query && (dst.values || dst.half_values)) {
    const float* values =
        rows.v + std::size_t{token} * rows.v_stride + head * width;
    for (unsigned d = tid; d < width; d += blockDim.x)
      dst.Store(false, plain + d, packed + d, values[d]);
  }
}
void NormalizeRows(NormRopeRows args, CachePlanes planes, unsigned rows,
                   hipStream_t stream) {
  if (rows && args.heads + planes.heads)
    NormRopeStore<<<dim3(args.heads + planes.heads, rows), 256, 0, stream>>>(
        args, planes);
}
}  // namespace

void WritePagedKv(const float* k, const float* v, float* kc, float* vc,
                  void* kh, void* vh, KvBlockTable table, unsigned layer,
                  unsigned start, const unsigned* device_pos, unsigned rows,
                  unsigned capacity, unsigned heads, unsigned width,
                  hipStream_t stream) {
  CopyRows({kc, vc, static_cast<__half*>(kh), static_cast<__half*>(vh), table,
            layer, capacity, heads, width},
           k, v, start, device_pos, rows, false, false, stream);
}
void ConvertKvPrefix(const float* k, const float* v, void* kh, void* vh,
                     KvBlockTable table, unsigned layer, unsigned rows,
                     unsigned capacity, unsigned heads, unsigned width,
                     hipStream_t stream) {
  CopyRows({nullptr, nullptr, static_cast<__half*>(kh),
            static_cast<__half*>(vh), table, layer, capacity, heads, width},
           k, v, 0, nullptr, rows, true, false, stream);
}
namespace kv {
void StoreHalfRows(const float* k, const float* v, __half* kc, __half* vc,
                   unsigned rows, unsigned width, const unsigned* start_pos,
                   hipStream_t stream, const unsigned* blocks) {
  const bool ring =
      reinterpret_cast<std::uintptr_t>(blocks) == attention::kKvarnFp16RowTag;
  CopyRows(
      {nullptr, nullptr, kc, vc, {ring ? nullptr : blocks, 0}, 0, 0, 1, width},
      k, v, 0, start_pos, rows, false, ring, stream);
}
void StoreKv(const float* src, __half* cache, unsigned rows, unsigned width,
             const unsigned* start_pos, hipStream_t stream,
             const unsigned* blocks) {
  StoreHalfRows(src, nullptr, cache, nullptr, rows, width, start_pos, stream,
                blocks);
}
}  // namespace kv
void NormalizeRotaryQK(float* q, float* k, const float* q_gamma,
                       const float* k_gamma, const unsigned* position,
                       unsigned rows, unsigned heads, unsigned kv_heads,
                       unsigned width, float theta, float eps,
                       hipStream_t stream) {
  const unsigned stride = kv_heads * width;
  NormalizeRows({q, k, nullptr, q_gamma, k_gamma, q, k, heads, stride, 0, 0,
                 width, position, theta, eps, nullptr, false},
                {nullptr, nullptr, nullptr, nullptr, {}, 0, 0, kv_heads, width},
                rows, stream);
}
void WriteRopeRingKv(const float* k, const float* v, const float* gamma,
                     __half* kc, __half* vc, unsigned k_stride,
                     unsigned v_stride, unsigned start, unsigned capacity,
                     unsigned rows, unsigned heads, unsigned width, float theta,
                     float eps, hipStream_t stream) {
  NormalizeRows({nullptr, k, v, nullptr, gamma, nullptr, nullptr, 0, k_stride,
                 v_stride, start, width, nullptr, theta, eps, nullptr, true},
                {nullptr, nullptr, kc, vc, {}, 0, capacity, heads, width}, rows,
                stream);
}
void LaunchFusedQKNormRoPEKvWrite(
    const float* q, const float* k, const float* v, const float* q_weight,
    const float* k_weight, float* q_out, float* k_out, float* k_cache,
    float* v_cache, void* k_cache_f16, void* v_cache_f16, KvBlockTable kv_table,
    std::uint32_t layer_idx, const std::uint32_t* d_pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, hipStream_t stream,
    const attention::DeviceRope* rope) {
  const auto stride = num_kv_heads * head_dim;
  NormalizeRows({q, k, v, q_weight, k_weight, q_out, k_out, num_heads, stride,
                 stride, 0, rotary_dim, d_pos, rope_theta, eps, rope, false},
                {k_cache, v_cache, static_cast<__half*>(k_cache_f16),
                 static_cast<__half*>(v_cache_f16), kv_table, layer_idx,
                 max_context, num_kv_heads, head_dim},
                1, stream);
}
void LaunchBatchedFusedQKNormRoPEKvWrite(
    const float* q, const float* k, const float* v, const float* q_weight,
    const float* k_weight, float* q_out, float* k_out, float* k_cache,
    float* v_cache, void* k_cache_f16, void* v_cache_f16, KvBlockTable kv_table,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, hipStream_t stream,
    const attention::DeviceRope* rope) {
  const auto stride = num_kv_heads * head_dim;
  NormalizeRows(
      {q, k, v, q_weight, k_weight, q_out, k_out, num_heads, stride, stride,
       start_pos, rotary_dim, nullptr, rope_theta, eps, rope, false},
      {k_cache, v_cache, static_cast<__half*>(k_cache_f16),
       static_cast<__half*>(v_cache_f16), kv_table, layer_idx, max_context,
       num_kv_heads, head_dim},
      batch_size, stream);
}
}  // namespace gufo::hip
