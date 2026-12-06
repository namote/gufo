#include "src/models/qwen_image_21/hip/blas.hpp"

#include <algorithm>
#include <array>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <stdexcept>
#include <tuple>

#include "src/core/hip/blaslt_cache.hpp"

namespace gufo::models::qwen_image_21::hip {
namespace {

void Check(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Qwen-Image hipBLASLt failed: " +
                             std::to_string(status));
}

struct Plan : core::hip::BlasLtPlan {
  hipblasLtMatmulPreference_t preference{};
  ~Plan() {
    if (preference)
      (void)hipblasLtMatmulPreferenceDestroy(preference);
  }
};

}  // namespace

struct Gemm::Impl
    : core::hip::BlasLtCache<std::tuple<int, int, int, bool, int, std::int64_t,
                                        std::int64_t, std::int64_t>,
                             Plan> {
  Impl() { Check(Open()); }
  Plan& Resolve(int rows, int channels, int inner, bool float_output,
                int batches = 1, std::int64_t weight_stride = 0,
                std::int64_t input_stride = 0, std::int64_t output_stride = 0) {
    const auto key =
        std::make_tuple(rows, channels, inner, float_output, batches,
                        weight_stride, input_stride, output_stride);
    if (auto* found = Find(key))
      return *found;
    auto plan = std::make_unique<Plan>();
    Check(plan->CreateOperation());
    Check(plan->TransposeWeights());
    Check(plan->CreateLayouts(HIP_R_16BF, float_output ? HIP_R_32F : HIP_R_16BF,
                              rows, channels, inner));
    if (batches > 1) {
      for (auto [layout, stride] : {std::pair{plan->a_layout, weight_stride},
                                    {plan->x_layout, input_stride},
                                    {plan->y_layout, output_stride}}) {
        Check(hipblasLtMatrixLayoutSetAttribute(
            layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batches,
            sizeof(batches)));
        Check(hipblasLtMatrixLayoutSetAttribute(
            layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
            sizeof(stride)));
      }
    }
    Check(hipblasLtMatmulPreferenceCreate(&plan->preference));
    const std::size_t workspace = 0;
    Check(hipblasLtMatmulPreferenceSetAttribute(
        plan->preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
        sizeof(workspace)));
    std::array<hipblasLtMatmulHeuristicResult_t, 16> candidates{};
    int count = 0;
    const auto status =
        plan->Heuristics(handle, plan->preference, candidates, &count);
    if (status != HIPBLAS_STATUS_NOT_SUPPORTED)
      Check(status);
    // Measured on this model's 256/1024/4096-row DiT and 1024-row VAE shapes.
    // The default FP32-output choices are 4–6x slower on gfx1151. Keep a
    // deterministic shape policy; requalify after hipBLASLt updates.
    const int rank = float_output   ? (channels < 256 ? 5 : 4)
                     : rows <= 512  ? 12
                     : rows >= 4096 ? 0
                                    : 1;
    if (status == HIPBLAS_STATUS_SUCCESS && count > 0) {
      const auto& selected = candidates[std::min(rank, count - 1)];
      plan->algorithm = selected.algo;
      plan->usable = selected.state == HIPBLAS_STATUS_SUCCESS &&
                     selected.workspaceSize == 0;
      if (plan->usable)
        (void)hipblaslt_ext::getSolutionNameFromAlgo(handle, plan->algorithm);
    }
    return *Store(key, std::move(plan));
  }
};

Gemm::Gemm() : impl_(std::make_unique<Impl>()) {}
Gemm::~Gemm() = default;

bool Gemm::Run(const void* weight, const void* input, void* output, int rows,
               int channels, int inner, bool float_output, hipStream_t stream) {
  // Small text/time embeddings retain the established vector-sized kernels.
  if (rows < 64)
    return false;
  auto& plan = impl_->Resolve(rows, channels, inner, float_output);
  if (!plan.usable)
    return false;
  const float alpha = 1, beta = 0;
  Check(hipblasLtMatmul(impl_->handle, plan.operation, &alpha, weight,
                        plan.a_layout, input, plan.x_layout, &beta, output,
                        plan.y_layout, output, plan.y_layout, &plan.algorithm,
                        nullptr, 0, stream));
  return true;
}

bool Gemm::RunBatched(const void* weight, const void* input, void* output,
                      int rows, int channels, int inner, int batches,
                      std::int64_t weight_stride, std::int64_t input_stride,
                      std::int64_t output_stride, hipStream_t stream) {
  if (rows < 64)
    return false;
  auto& plan = impl_->Resolve(rows, channels, inner, true, batches,
                              weight_stride, input_stride, output_stride);
  if (!plan.usable)
    return false;
  const float alpha = 1, beta = 0;
  Check(hipblasLtMatmul(impl_->handle, plan.operation, &alpha, weight,
                        plan.a_layout, input, plan.x_layout, &beta, output,
                        plan.y_layout, output, plan.y_layout, &plan.algorithm,
                        nullptr, 0, stream));
  return true;
}

}  // namespace gufo::models::qwen_image_21::hip
