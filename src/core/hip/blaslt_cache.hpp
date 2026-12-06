#ifndef GUFO_CORE_HIP_BLASLT_CACHE_HPP_
#define GUFO_CORE_HIP_BLASLT_CACHE_HPP_

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cstddef>
#include <map>
#include <memory>
#include <utility>

namespace gufo::core::hip {

struct BlasLtPlan {
  hipblasLtMatmulDesc_t operation{};
  hipblasLtMatrixLayout_t a_layout{}, x_layout{}, y_layout{};
  hipblasLtMatmulAlgo_t algorithm{};
  std::size_t workspace_bytes{};
  bool usable{};

  BlasLtPlan() = default;
  BlasLtPlan(const BlasLtPlan&) = delete;
  BlasLtPlan& operator=(const BlasLtPlan&) = delete;
  ~BlasLtPlan() {
    if (y_layout)
      (void)hipblasLtMatrixLayoutDestroy(y_layout);
    if (x_layout)
      (void)hipblasLtMatrixLayoutDestroy(x_layout);
    if (a_layout)
      (void)hipblasLtMatrixLayoutDestroy(a_layout);
    if (operation)
      (void)hipblasLtMatmulDescDestroy(operation);
  }

  hipblasStatus_t CreateLayouts(hipDataType input, hipDataType output,
                                std::size_t rows, std::size_t m,
                                std::size_t k) {
    auto status = hipblasLtMatrixLayoutCreate(&a_layout, input, k, m, k);
    if (status == HIPBLAS_STATUS_SUCCESS)
      status = hipblasLtMatrixLayoutCreate(&x_layout, input, k, rows, k);
    if (status == HIPBLAS_STATUS_SUCCESS)
      status = hipblasLtMatrixLayoutCreate(&y_layout, output, m, rows, m);
    return status;
  }
  hipblasStatus_t CreateOperation() {
    return hipblasLtMatmulDescCreate(&operation, HIPBLAS_COMPUTE_32F,
                                     HIP_R_32F);
  }
  hipblasStatus_t TransposeWeights() {
    constexpr auto transpose = HIPBLAS_OP_T;
    return hipblasLtMatmulDescSetAttribute(
        operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose));
  }
  template<class Candidates>
  hipblasStatus_t Heuristics(hipblasLtHandle_t handle,
                             hipblasLtMatmulPreference_t preference,
                             Candidates& candidates, int* count) const {
    return hipblasLtMatmulAlgoGetHeuristic(
        handle, operation, a_layout, x_layout, y_layout, y_layout, preference,
        static_cast<int>(candidates.size()), candidates.data(), count);
  }
};

/// The caller chooses the key, algorithm and whether to cache an unusable plan.
/// Cached descriptors and workspace are released before the library handle.
template<class Key, class Plan = BlasLtPlan>
class BlasLtCache {
public:
  BlasLtCache() = default;
  BlasLtCache(const BlasLtCache&) = delete;
  BlasLtCache& operator=(const BlasLtCache&) = delete;
  ~BlasLtCache() {
    plans_.clear();
    if (workspace)
      (void)hipFree(workspace);
    if (handle)
      (void)hipblasLtDestroy(handle);
  }
  hipblasStatus_t Open() {
    if (handle)
      return HIPBLAS_STATUS_SUCCESS;
    hipblasLtHandle_t created = nullptr;
    const auto status = hipblasLtCreate(&created);
    if (status == HIPBLAS_STATUS_SUCCESS)
      handle = created;
    return status;
  }
  void ReserveWorkspace(std::size_t bytes) {
    if (bytes <= workspace_capacity)
      return;
    void* replacement = nullptr;
    if (hipMalloc(&replacement, bytes) == hipSuccess) {
      if (workspace)
        (void)hipFree(workspace);
      workspace = replacement;
      workspace_capacity = bytes;
    }
  }
  Plan* Find(const Key& key) const {
    auto found = plans_.find(key);
    return found == plans_.end() ? nullptr : found->second.get();
  }
  Plan* Store(const Key& key, std::unique_ptr<Plan> plan) {
    return plans_.insert_or_assign(key, std::move(plan)).first->second.get();
  }
  const auto& plans() const { return plans_; }

  hipblasLtHandle_t handle{};
  void* workspace{};
  std::size_t workspace_capacity{};

private:
  std::map<Key, std::unique_ptr<Plan>> plans_;
};

}  // namespace gufo::core::hip
#endif
