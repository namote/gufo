#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "src/core/hip/hip_utils.hpp"
#include "src/kernels/rocm/sampling/argmax.hpp"
#include "src/kernels/rocm/sampling/row_argmax.hpp"

namespace gufo::hip {
namespace {

constexpr std::size_t kArgmaxTile = 4096;

}  // namespace

template<bool Partial = false, bool MapIndices = false, bool MaxElement = false,
         bool RejectNonFinite = false>
struct LogitRows {
  const float* logits;
  std::uint32_t* out_tokens;
  std::size_t vocab_size, row_stride;
  float* partial_values{};
  std::uint32_t* partial_tokens{};
  const float* first_logits{};
  std::size_t first_stride{};

  __device__ IndexedScore Scan() const {
    const std::size_t row = Partial ? blockIdx.y : blockIdx.x;
    const float* row_logits = logits + (row * row_stride);
    const std::size_t begin = Partial ? blockIdx.x * kArgmaxTile : 0;
    const std::size_t end = Partial && begin + kArgmaxTile < vocab_size
                                ? begin + kArgmaxTile
                                : vocab_size;

    IndexedScore best{-INFINITY, kInvalidSampleToken};
    for (std::size_t index = begin + threadIdx.x; index < end;
         index += blockDim.x) {
      const float value = row_logits[index];
      const auto candidate = MapIndices
                                 ? partial_tokens[row * vocab_size + index]
                                 : static_cast<std::uint32_t>(index);
      if constexpr (RejectNonFinite) {
        if (!isfinite(value)) {
          return {INFINITY, kInvalidSampleToken};
        }
      }
      if (MaxElement ? !isnan(value) : isfinite(value))
        best.Include({value, candidate});
    }
    return best;
  }

  __device__ void Store(IndexedScore winner) const {
    if (threadIdx.x != 0)
      return;
    const std::size_t row = Partial ? blockIdx.y : blockIdx.x;
    if constexpr (Partial) {
      const auto offset = row * gridDim.x + blockIdx.x;
      partial_values[offset] = winner.score;
      partial_tokens[offset] = winner.index;
    } else {
      if constexpr (MaxElement)
        out_tokens[row] =
            isnan(first_logits[row * first_stride]) ? 0 : winner.index;
      else
        out_tokens[row] = winner.index;
    }
  }
};

hipError_t PrepareBatchedGPUArgmax() {
  for (const void* kernel :
       {reinterpret_cast<const void*>(RowArgmaxKernel<LogitRows<true>>),
        reinterpret_cast<const void*>(RowArgmaxKernel<LogitRows<false, true>>),
        reinterpret_cast<const void*>(RowArgmaxKernel<LogitRows<>>)}) {
    hipFuncAttributes attributes{};
    const auto status = hipFuncGetAttributes(&attributes, kernel);
    if (status != hipSuccess)
      return status;
  }
  return hipSuccess;
}

template<bool MaxElement, bool RejectNonFinite = false>
void ReduceRows(const float* logits, std::uint32_t* out_tokens,
                std::size_t batch_size, std::size_t vocab_size,
                std::span<float> scratch, hipStream_t stream,
                std::size_t row_stride) {
  if (row_stride == 0)
    row_stride = vocab_size;
  if (row_stride < vocab_size)
    throw std::invalid_argument("argmax row stride is shorter than vocabulary");
  if (batch_size == 0 || vocab_size == 0) {
    return;
  }
  const auto partials = (vocab_size - 1) / kArgmaxTile + 1;
  if (partials > 1 && batch_size <= scratch.size() / (2 * partials)) {
    // FFN output scratch is free after the head projection. Parallel vocabulary
    // tiles keep large rows from serializing their reads in one workgroup.
    auto* const indices = reinterpret_cast<std::uint32_t*>(
        scratch.data() + batch_size * partials);
    RowArgmaxKernel<<<dim3(static_cast<unsigned>(partials),
                           static_cast<unsigned>(batch_size)),
                      kRowArgmaxThreads, 0, stream>>>(
        LogitRows<true, false, MaxElement, RejectNonFinite>{
            logits, out_tokens, vocab_size, row_stride, scratch.data(),
            indices});
    RowArgmaxKernel<<<static_cast<unsigned>(batch_size), kRowArgmaxThreads, 0,
                      stream>>>(
        LogitRows<false, true, MaxElement, RejectNonFinite>{
            scratch.data(), out_tokens, partials, partials, nullptr, indices,
            logits, row_stride});
  } else {
    RowArgmaxKernel<<<static_cast<unsigned>(batch_size), kRowArgmaxThreads, 0,
                      stream>>>(
        LogitRows<false, false, MaxElement, RejectNonFinite>{
            logits, out_tokens, vocab_size, row_stride, nullptr, nullptr,
            logits, row_stride});
  }
}

void LaunchGPUArgmax(const float* logits, std::uint32_t* out_token,
                     std::size_t vocab_size, hipStream_t stream) {
  RowArgmaxKernel<<<1, kRowArgmaxThreads, 0, stream>>>(
      LogitRows<>{logits, out_token, vocab_size, vocab_size});
}

void LaunchBatchedGPUArgmax(const float* logits, std::uint32_t* out_tokens,
                            std::size_t batch_size, std::size_t vocab_size,
                            std::span<float> scratch, hipStream_t stream,
                            std::size_t row_stride) {
  ReduceRows<false>(logits, out_tokens, batch_size, vocab_size, scratch, stream,
                    row_stride);
}

void LaunchCheckedArgmax(const float* logits, std::uint32_t* out,
                         std::size_t vocab_size, std::span<float> scratch,
                         hipStream_t stream) {
  if (!vocab_size) {
    HIP_CHECK(hipMemsetAsync(out, 0xff, sizeof(*out), stream));
    return;
  }
  ReduceRows<false, true>(logits, out, 1, vocab_size, scratch, stream,
                          vocab_size);
}

void LaunchRowMaxElement(const float* logits, std::uint32_t* out_tokens,
                         std::size_t rows, std::size_t vocab_size,
                         std::span<float> scratch, hipStream_t stream,
                         std::size_t row_stride) {
  ReduceRows<true>(logits, out_tokens, rows, vocab_size, scratch, stream,
                   row_stride);
}

}  // namespace gufo::hip
#endif
