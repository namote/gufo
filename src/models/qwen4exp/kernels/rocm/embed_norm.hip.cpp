// RMSNorm rows.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include "src/kernels/rocm/elementwise/prefetch.hpp"
#include "src/kernels/rocm/norm/rows.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {

void RmsNormRows(const float* x, const float* gamma, float* out,
                 std::uint32_t n_rows, std::uint32_t dim, std::uint32_t groups,
                 float eps, hipStream_t stream, void* tiled) {
  const auto width = dim / groups;
  hip::norm::RmsRows(x, width, gamma, out, width, width,
                     std::size_t(n_rows) * groups, eps, stream, nullptr,
                     nullptr, groups, nullptr, nullptr, nullptr, tiled);
}

// Loaded at executor creation (code_objects.hpp); the prefetch kernel
// instantiated here anchors this file's code object.
const CodeObjectAnchor kCodeObject{hip::elementwise::Prefetch<PrefetchRanges>};

}  // namespace gufo::models::qwen4exp::rocm
