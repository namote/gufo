#include "src/kernels/rocm/elementwise/prefetch.hpp"
#include "src/kernels/rocm/elementwise/prefetch_ranges.hpp"

namespace gufo::hip::elementwise {

void LaunchPrefetchRanges(const PrefetchRanges& ranges, std::uint32_t blocks,
                          hipStream_t stream) {
  if (ranges.n == 0 || blocks == 0)
    return;
  hipLaunchKernelGGL(Prefetch<PrefetchRanges>, dim3(blocks), dim3(256), 0,
                     stream, ranges, nullptr);
}

hipError_t PreparePrefetchRanges() {
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(
      &attributes, reinterpret_cast<const void*>(Prefetch<PrefetchRanges>));
}

}  // namespace gufo::hip::elementwise
