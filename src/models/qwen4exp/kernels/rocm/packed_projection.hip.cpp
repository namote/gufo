#include <limits>

#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen4exp/kernels/rocm/mmq/qfn_mmq_prelude.h"

namespace qfn_mmq {
#include "common.hpp"
void qfn_mmq_sanitize_f32(float*, uint64_t, hipStream_t);

namespace q8 = ::gufo::hip::w8a8;
void quantize_row_q8_1_hip(const float* x, const int32_t* ids, void* out,
                           ggml_type, int64_t k, int64_t row_stride,
                           int64_t plane_stride, int64_t batch_stride,
                           int64_t padded, int64_t rows, int64_t planes,
                           int64_t batches, hipStream_t stream) {
  GGML_ASSERT(!ids && padded % 32 == 0);
  const q8::RowView view{size_t(k),           size_t(padded),
                         size_t(rows),        size_t(planes),
                         size_t(row_stride),  size_t(plane_stride),
                         size_t(batch_stride)};
  q8::PackQ8Rows<false>
      <<<dim3((padded + 255) / 256, rows, planes * batches), 256, 0, stream>>>(
          x, out, view, nullptr, nullptr, nullptr);
}

void quantize_row_q8_1_by_expert_hip(const float* x, const int32_t* ids,
                                     void* out, int32_t* experts,
                                     int32_t* slots, int64_t k, int64_t stride,
                                     int64_t padded, int rows,
                                     hipStream_t stream) {
  GGML_ASSERT(padded % 32 == 0 && rows > 0);
  const q8::RowView view{
      size_t(k), size_t(padded), size_t(rows), 1, size_t(stride), 0, 0};
  q8::PackQ8Rows<true><<<dim3((padded + 255) / 256, rows), 256, 0, stream>>>(
      x, out, view, ids, experts, slots);
}
}  // namespace qfn_mmq

// Preserve the packed projection entry point used by the GGUF executor and
// tools.
extern "C" int qfn_mmq_q8_0_dense_vec_preq(const void* w, const void* gate,
                                           const void* x, float* out, int m,
                                           int n, int k, hipStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0)
    return -1;
  const auto stride =
      qfn_mmq_q8_1_bytes(1, k) / sizeof(::gufo::hip::w8a8::Q8_1Block);
  return ::gufo::hip::w8a8::PackedGemm(w, gate, x, out, n, m, k, stride, stream)
             ? 0
             : -1;
}

// The stream pool keeps graph-captured activation addresses valid as it grows.
extern "C" int qfn_mmq_q8_0_dense(const void* w, const float* x, float* out,
                                  int m, int n, int k, hipStream_t stream) {
  if (!w || !x || !out || m <= 0 || n <= 0 || k <= 0 || k % 32)
    return -1;
  int device;
  if (hipGetDevice(&device) != hipSuccess)
    return -1;
  namespace q8 = ::gufo::hip::w8a8;
  qfn_mmq::ggml_hip_pool_alloc<char> scratch(
      qfn_mmq::qfn_pool_for_stream(device, stream),
      ::gufo::hip::Q8ActTiledBytes(n, k));
  q8::QuantizeTiled<q8::Layout::kReciprocalScale>(x, scratch.get(), nullptr, n,
                                                  k, stream);
  if (hipGetLastError() != hipSuccess)
    return -2;
  if (!q8::Gemm(w, scratch.get(), out, n, m, k, stream) ||
      hipGetLastError() != hipSuccess)
    return -3;
  qfn_mmq::qfn_mmq_sanitize_f32(out, std::size_t{static_cast<unsigned>(m)} * n,
                                stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

// Raw MMQ uses F32 activation scales. Its compact expert map skips inactive
// slots, so their destination is left untouched. Dense/vector entries have
// separate Q8_1 rounding and nonfinite output contracts.
extern "C" int qfn_mmq_q8_0_moe_raw(const void* w, const float* x,
                                    const int32_t* ids, float* out, int m,
                                    int k, int tokens, int experts, int used,
                                    hipStream_t stream) {
  namespace q8 = ::gufo::hip::w8a8;
  if (!w || !x || !ids || !out || m <= 0 || k <= 0 || k % 32 || tokens <= 0 ||
      used <= 0 || used > experts ||
      tokens > std::numeric_limits<int>::max() / used)
    return -1;
  int device;
  if (hipGetDevice(&device) != hipSuccess)
    return -1;
  auto& pool = qfn_mmq::qfn_pool_for_stream(device, stream);
  const size_t pairs = size_t(tokens) * used;
  qfn_mmq::ggml_hip_pool_alloc<int32_t> maps(pool,
                                             2 * pairs + size_t(experts) + 1);
  int32_t *source = maps.get(), *dest = source + pairs, *bounds = dest + pairs;
  if (qfn_mmq_build_ids_maps(ids, source, dest, bounds, experts, tokens, used,
                             1, used, 1, stream))
    return -2;
  qfn_mmq::ggml_hip_pool_alloc<char> tiled(
      pool, ::gufo::hip::Q8ActTiledBytes(tokens, k));
  q8::QuantizeTiled<q8::Layout::kReciprocalScale>(x, tiled.get(), nullptr,
                                                  tokens, k, stream);
  if (hipGetLastError() != hipSuccess)
    return -3;
  q8::RoutedTiledGemm(w, tiled.get(), out, source, dest, bounds, tokens,
                      experts, used, m, k, stream);
  return hipGetLastError() == hipSuccess ? 0 : -4;
}

namespace qfn_mmq {
// The vector entry point validates dimensions, paired/gated outputs and
// optional prequantized input before crossing this adapter.
int Q8RoutedVector(const void* w, const void* other, const float* x,
                   const void* packed, const int32_t* ids, float* out,
                   float* second, int m, int k, int tokens, int experts,
                   int used, hipStream_t stream) {
  namespace q8 = ::gufo::hip::w8a8;
  if (tokens > std::numeric_limits<int>::max() / used)
    return -1;
  const auto stride = qfn_mmq_q8_1_bytes(1, k) / sizeof(q8::Q8_1Block);
  ggml_hip_pool_alloc<char> scratch;
  if (!packed) {
    int device;
    if (hipGetDevice(&device) != hipSuccess)
      return -1;
    scratch.alloc(qfn_pool_for_stream(device, stream),
                  qfn_mmq_q8_1_bytes(tokens, k));
    if (qfn_mmq_quantize_q8_1(x, scratch.get(), tokens, k, stream))
      return -2;
    packed = scratch.get();
  }
  return q8::RoutedPackedGemm(w, other, packed, ids, out, second, tokens,
                              experts, used, m, k, stride, stream)
             ? 0
             : -3;
}
}  // namespace qfn_mmq

namespace gufo::models::qwen4exp::rocm {
const CodeObjectAnchor kPackedProjectionCodeObject{
    ::gufo::hip::w8a8::QuantizeTiles<
        ::gufo::hip::w8a8::Layout::kReciprocalScale, float>};
}
