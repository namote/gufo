#include <stdexcept>

#include "src/core/quant/exl3/gemv.hpp"
#include "src/core/quant/exl3/prefill_gemm.hpp"

namespace gufo::hip {
namespace {

struct Exl3DensePrefillArguments {
  Exl3DensePrefillProblem problems[kExl3FastMaxGroup];
  unsigned count;
};
__global__ void PrepareExl3DensePrefillKernel(Exl3DensePrefillArguments args,
                                              Exl3RotateProblem* rotations,
                                              Exl3GemmProblem* gemms) {
  const auto i = threadIdx.x;
  if (i >= args.count)
    return;
  const auto p = args.problems[i];
  rotations[i] = {p.x, p.x_stride, nullptr, p.suh, p.rotated, p.rows, 0};
  gemms[i] = {p.trellis, p.svh, p.rotated, p.y, p.rows, p.trellis_rows};
}

}  // namespace

void PrepareExl3DensePrefill(std::span<const Exl3DensePrefillProblem> problems,
                             Exl3RotateProblem* rotations,
                             Exl3GemmProblem* gemms, hipStream_t stream) {
  if (problems.empty() || problems.size() > kExl3FastMaxGroup)
    throw std::invalid_argument("EXL3 dense prefill requires 1..3 projections");
  Exl3DensePrefillArguments args{};
  args.count = static_cast<unsigned>(problems.size());
  for (unsigned i = 0; i < args.count; ++i)
    args.problems[i] = problems[i];
  hipLaunchKernelGGL(PrepareExl3DensePrefillKernel, dim3(1), dim3(32), 0,
                     stream, args, rotations, gemms);
}

}  // namespace gufo::hip
