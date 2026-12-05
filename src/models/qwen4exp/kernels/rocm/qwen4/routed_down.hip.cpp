// Wide routed down projection over 128-token tiles with Q5_K weights
// (Qwen4-35B-A3B UD-Q4_K_XL stores the routed down banks of layers 0-15 as
// Q5_K).
//
// Imported from upstream gufo
// src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp@816c2f8a
// (RoutedDownF16Kernel<WeightType::kQ5_K> and its RoutedF16Gemm dispatch).
// Upstream's change against its Flash-Next kernel is the Q5_K decode: per K32
// block, the superblock's 6-bit scale and minimum (as RoutedF16GEMMKernel
// forms them), the block's high bits gathered into the Q5_1 high-bit word of
// this lane's K16 half, and the nibble select folded into the code load. It
// is part of the shared kernel (../routed_down.hpp); this unit holds its
// Q5_K instance, routed_f16.hip.cpp the Q5_1 and Q8_0 ones.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include "src/models/qwen4exp/kernels/rocm/routed_down.hpp"

#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"
#include "src/models/qwen4exp/kernels/rocm/qwen4/kernels.hpp"

namespace gufo::models::qwen4exp::rocm::qwen4 {

bool RoutedDownQ5KF16Gemm(const void* w, const __half* x,
                          const std::int32_t* tiles, std::uint32_t n_tiles,
                          const std::int32_t* pad_bounds,
                          const std::int32_t* rows_in,
                          const std::int32_t* rows_out, __half* out,
                          std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || k % 256 != 0 || n_tiles == 0 || out == nullptr)
    return false;
  const dim3 grid(static_cast<unsigned int>((m + 127) / 128), n_tiles);
  hipLaunchKernelGGL(routed_down::RoutedDownF16Kernel<WeightType::kQ5_K>, grid,
                     dim3(kThreads), 0, stream, w, x, tiles, pad_bounds,
                     rows_in, rows_out, out, m, k);
  return true;
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{
    routed_down::RoutedDownF16Kernel<WeightType::kQ5_K>,
    CodeObjectUse::kRoutedDownQ5K};

}  // namespace gufo::models::qwen4exp::rocm::qwen4
