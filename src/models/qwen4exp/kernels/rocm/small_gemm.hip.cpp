#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/dense_launch.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {
template<WeightType Type>
void Project(const void* w, const float* x, float* out, unsigned tokens,
             unsigned m, unsigned k, hipStream_t stream) {
  if (!tokens)
    throw std::logic_error("small projection requires at least one row");
  ::gufo::hip::gemm::LaunchRows(static_cast<const DenseWeight<Type>*>(w), x,
                                out, tokens, m, k, k, m, stream);
}
struct HcSilu {
  __device__ float operator()(float x) const { return SiluF(0.25F * x); }
};
}  // namespace

SmallGemmLaunch ResolveSmallGemm(WeightType type) {
  switch (type) {
    case WeightType::kF32:
      return Project<WeightType::kF32>;
    case WeightType::kF16:
      return Project<WeightType::kF16>;
    case WeightType::kBF16:
      return Project<WeightType::kBF16>;
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               unsigned tokens, unsigned m, unsigned k, hipStream_t stream) {
  ResolveSmallGemm(type)(w, x, out, tokens, m, k, stream);
}

void SmallGemmStable(const void* w, WeightType type, const float* x, float* out,
                     unsigned tokens, unsigned m, unsigned k,
                     hipStream_t stream) {
  SmallGemm(w, type, x, out, tokens, m, k, stream);
}

void HcDownSiluF16(const void* w, const float* x, float* out, unsigned tokens,
                   hipStream_t stream, unsigned m, unsigned k) {
  if (!tokens)
    throw std::logic_error("HC down projection requires at least one row");
  ::gufo::hip::gemm::LaunchRows(static_cast<const __half*>(w), x, out, tokens,
                                m, k, k, m, stream, HcSilu{});
}
const CodeObjectAnchor kCodeObject{
    ::gufo::hip::gemm::RowGemm<1,
                               ::gufo::hip::gemm::LinearRows<__half, float>>};
}  // namespace gufo::models::qwen4exp::rocm
