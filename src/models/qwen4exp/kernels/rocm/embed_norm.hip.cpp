// Token embedding lookup, RMSNorm rows and the decode weight prefetch.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include "src/kernels/rocm/elementwise/prefetch.hpp"
#include "src/kernels/rocm/embedding/lookup.hpp"
#include "src/kernels/rocm/norm/rows.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {

hip::embedding::BroadcastLookup ResolveEmbedTokens(core::GgmlType type,
                                                   unsigned width) {
  return hip::embedding::ResolveBroadcastLookup(type, width);
}

void RmsNormRows(const float* x, const float* gamma, float* out,
                 std::uint32_t n_rows, std::uint32_t dim, std::uint32_t groups,
                 float eps, hipStream_t stream, void* tiled) {
  const auto width = dim / groups;
  hip::norm::RmsRows(x, width, gamma, out, width, width,
                     std::size_t(n_rows) * groups, eps, stream, nullptr,
                     nullptr, groups, nullptr, nullptr, nullptr, tiled);
}

void PrefetchRangesKernelLaunch(const PrefetchRanges& ranges,
                                std::uint32_t blocks, hipStream_t stream) {
  if (ranges.n == 0 || blocks == 0)
    return;
  hipLaunchKernelGGL(hip::elementwise::Prefetch<PrefetchRanges>, dim3(blocks),
                     dim3(256), 0, stream, ranges, nullptr);
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{hip::elementwise::Prefetch<PrefetchRanges>};

}  // namespace gufo::models::qwen4exp::rocm
