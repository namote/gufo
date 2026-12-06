#include <algorithm>
#include <limits>

#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"

namespace gufo::hip::ggml {
namespace {
// Offsets and destinations are nonnegative int32 indices.
bool BucketsFit(unsigned tokens, unsigned experts, unsigned used,
                unsigned alignment) {
  constexpr uint64_t limit = std::numeric_limits<int>::max();
  const uint64_t pairs = uint64_t(tokens) * used;
  return tokens && experts && used && alignment && pairs <= limit &&
         uint64_t(experts) * (alignment - 1) <= limit - pairs;
}
__global__ void CountAssignments(const int* ids, int* counts, unsigned pairs,
                                 unsigned experts, unsigned used,
                                 unsigned stride) {
  const unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < pairs) {
    const unsigned e = ids[size_t(p / used) * stride + p % used];
    if (e < experts)
      atomicAdd(counts + e, 1);
  }
}
__global__ void BucketOffsets(int* offsets, const unsigned* counts,
                              int* cursors, unsigned experts, unsigned align) {
  int end = 0;
  for (unsigned e = 0; e < experts; ++e) {
    const unsigned count = counts ? counts[e] : unsigned(offsets[e]);
    if (cursors)
      cursors[e] = 0;
    offsets[e] = end;
    end += (count + align - 1) / align * align;
  }
  offsets[experts] = end;
}
__global__ void GatherAssignments(const int* ids, const int* offsets, int* src,
                                  int* dst, unsigned pairs, unsigned used,
                                  unsigned stride, unsigned source_stride) {
  const unsigned e = blockIdx.x, lane = threadIdx.x % 32,
                 wave = threadIdx.x / 32;
  unsigned first = offsets[e];
  const unsigned end = offsets[e + 1];
  if (first == end)
    return;
  __shared__ unsigned counts[8];
  for (unsigned base = 0; base < pairs; base += blockDim.x) {
    const unsigned p = base + threadIdx.x;
    const bool selected =
        p < pairs && ids[size_t(p / used) * stride + p % used] == int(e);
    const unsigned mask = __ballot(selected);
    if (lane == 0)
      counts[wave] = __popc(mask);
    __syncthreads();
    unsigned pos = first + __popc(mask & ((1U << lane) - 1));
    for (unsigned w = 0; w < 8; ++w) {
      if (w < wave)
        pos += counts[w];
      first += counts[w];
    }
    if (selected) {
      src[pos] = (p / used) * source_stride;
      dst[pos] = p;
    }
    __syncthreads();
  }
  for (unsigned p = first + threadIdx.x; p < end; p += blockDim.x)
    src[p] = dst[p] = -1;
}
__global__ void ScatterAssignments(const int* ids, const unsigned* counts,
                                   int* cursors, const int* offsets, int* src,
                                   int* dst, unsigned pairs, unsigned experts,
                                   unsigned used) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < experts) {
    for (int pos = offsets[i] + counts[i]; pos < offsets[i + 1]; ++pos)
      src[pos] = dst[pos] = -1;
  }
  if (i >= pairs)
    return;
  const unsigned e = ids[i];
  if (e >= experts)
    return;
  const int pos = offsets[e] + atomicAdd(cursors + e, 1);
  src[pos] = i / used;
  dst[pos] = i;
}
}  // namespace

hipError_t GroupRows(const int* ids, int* source, int* destination,
                     int* offsets, unsigned tokens, unsigned experts,
                     unsigned used, unsigned ids_stride, unsigned source_stride,
                     unsigned alignment, hipStream_t stream) {
  if (!ids || !source || !destination || !offsets ||
      !BucketsFit(tokens, experts, used, alignment) || ids_stride < used ||
      !source_stride ||
      uint64_t(tokens - 1) * source_stride > std::numeric_limits<int>::max())
    return hipErrorInvalidValue;
  if (auto status = hipMemsetAsync(offsets, 0, experts * sizeof(int), stream);
      status != hipSuccess)
    return status;
  const unsigned pairs = tokens * used;
  CountAssignments<<<(pairs + 255) / 256, 256, 0, stream>>>(
      ids, offsets, pairs, experts, used, ids_stride);
  if (auto status = hipGetLastError(); status != hipSuccess)
    return status;
  BucketOffsets<<<1, 1, 0, stream>>>(offsets, nullptr, nullptr, experts,
                                     alignment);
  if (auto status = hipGetLastError(); status != hipSuccess)
    return status;
  GatherAssignments<<<experts, 256, 0, stream>>>(ids, offsets, source,
                                                 destination, pairs, used,
                                                 ids_stride, source_stride);
  return hipGetLastError();
}

hipError_t GroupCountedRows(const int* ids, const unsigned* counts,
                            int* cursors, int* source, int* destination,
                            int* offsets, unsigned tokens, unsigned experts,
                            unsigned used, unsigned alignment,
                            hipStream_t stream) {
  if (!ids || !counts || !cursors || !source || !destination || !offsets ||
      !BucketsFit(tokens, experts, used, alignment))
    return hipErrorInvalidValue;
  const unsigned pairs = tokens * used, work = std::max(experts, pairs);
  BucketOffsets<<<1, 1, 0, stream>>>(offsets, counts, cursors, experts,
                                     alignment);
  if (auto status = hipGetLastError(); status != hipSuccess)
    return status;
  ScatterAssignments<<<1 + (work - 1) / 256, 256, 0, stream>>>(
      ids, counts, cursors, offsets, source, destination, pairs, experts, used);
  return hipGetLastError();
}

hipError_t PackRows(const float* input, void* output, unsigned rows, unsigned k,
                    hipStream_t stream) {
  if (!input || !output || !rows || !k)
    return hipErrorInvalidValue;
  const size_t padded = ((size_t(k) + 31) / 32) * 32;
  const w8a8::RowView view{k, padded, rows, 1, k, 0, 0};
  w8a8::PackQ8Rows<false><<<dim3((padded + 255) / 256, rows), 256, 0, stream>>>(
      input, output, view, nullptr, nullptr, nullptr);
  return hipGetLastError();
}
hipError_t PackTiles(const float* input, void* output, unsigned rows,
                     unsigned k, hipStream_t stream) {
  if (!input || !output || !rows || !k || k % 32)
    return hipErrorInvalidValue;
  w8a8::QuantizeTiled<w8a8::Layout::kReciprocalScale>(input, output, nullptr,
                                                      rows, k, stream);
  return hipGetLastError();
}
bool ProjectPacked(core::GgmlType type, const void* weights, const void* gate,
                   const void* x, float* out, unsigned m, unsigned tokens,
                   unsigned k, hipStream_t stream) {
  if (type == core::GgmlType::kQ8_0)
    return w8a8::PackedGemm(weights, gate, x, out, tokens, m, k, k / 32,
                            stream);
  return ProjectIndexed(type, gate ? gate : weights, gate ? weights : nullptr,
                        x, out, nullptr, m, k, {.pairs = tokens},
                        Input::kPackedQ8, stream);
}
hipError_t PrepareRows() {
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(&attributes,
                              reinterpret_cast<const void*>(GatherAssignments));
}
}  // namespace gufo::hip::ggml
