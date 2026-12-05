#ifndef GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECTS_HPP_
#define GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECTS_HPP_

// HIP loads a translation unit's code object on the first launch of any of
// its kernels. This model family's kernels span 27 translation units, so the
// first decode token and the first draft pass of a process otherwise pay for
// the ones prefill did not touch (40 ms of launch stalls in Qwen4's first
// request). Every kernel translation unit under kernels/rocm/ registers one
// of its kernels here, and the executor loads the ones its weights and routes
// use once at creation (LoadCodeObjects). Kernels of other libraries
// (gufo_core's EXL3 GEMV, hipBLAS/hipBLASLt) still load on first use.

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::models::qwen4exp::rocm {

/// Which models launch a translation unit's kernels: every model, or only
/// the models whose weights or stored routes (route_policy.hpp) reach the
/// unit. code_object_routes.hpp decides the keyed uses from a RoutePolicy.
enum class CodeObjectUse {
  kEveryModel,
  kExl3Weights,  ///< only models with EXL3 weights
  // The qwen4/ units, by the route that launches them:
  kWmmaPrefillHeads16,  ///< route::WmmaPrefill::kHeads16
  kDenseGemmQwen4,      ///< qwen4/dense_gemm.hip.cpp's four routes
  kRoutedDownQ5K,       ///< route::RoutedDown::kQ5K (a Q5_K expert down bank)
  kHcMixerHidden2048,   ///< route::FusedHcMixerKernel::kHidden2048Rank256
};

/// The keyed uses a model loads (kEveryModel always loads).
struct CodeObjectNeeds {
  bool exl3_weights = false;
  bool wmma_prefill_heads16 = false;
  bool dense_gemm_qwen4 = false;
  bool routed_down_q5k = false;
  bool hc_mixer_hidden2048 = false;

  constexpr bool Loads(CodeObjectUse use) const noexcept {
    switch (use) {
      case CodeObjectUse::kEveryModel:
        return true;
      case CodeObjectUse::kExl3Weights:
        return exl3_weights;
      case CodeObjectUse::kWmmaPrefillHeads16:
        return wmma_prefill_heads16;
      case CodeObjectUse::kDenseGemmQwen4:
        return dense_gemm_qwen4;
      case CodeObjectUse::kRoutedDownQ5K:
        return routed_down_q5k;
      case CodeObjectUse::kHcMixerHidden2048:
        return hc_mixer_hidden2048;
    }
    return true;
  }
};

namespace code_objects {

inline constexpr std::size_t kCapacity = 64;

/// Must stay a literal type with constant member initializers: the registry
/// below is then constant-initialized, so registration during static
/// initialization of any translation unit finds it ready.
struct Registry {
  const void* kernels[kCapacity]{};
  CodeObjectUse uses[kCapacity]{};
  std::size_t count = 0;
  bool overflow = false;  ///< more anchors than kCapacity
};

inline Registry registry;

}  // namespace code_objects

/// One kernel of the translation unit that defines it, at namespace scope:
///   const CodeObjectAnchor kCodeObject{SomeKernel};
class CodeObjectAnchor {
public:
  template<typename... Args>
  explicit CodeObjectAnchor(
      void (*kernel)(Args...),
      CodeObjectUse use = CodeObjectUse::kEveryModel) noexcept {
    auto& r = code_objects::registry;
    if (r.count < code_objects::kCapacity) {
      r.kernels[r.count] = reinterpret_cast<const void*>(kernel);
      r.uses[r.count++] = use;
    } else {
      r.overflow = true;
    }
  }
};

/// Loads the registered code objects `needs` selects, on the current device.
/// HIP resolves a kernel's code object when its attributes are first
/// queried, as on its first launch, without launching anything.
inline hipError_t LoadCodeObjects(const CodeObjectNeeds& needs) noexcept {
  const auto& r = code_objects::registry;
  if (r.overflow)
    return hipErrorInvalidValue;
  for (std::size_t i = 0; i < r.count; ++i) {
    if (!needs.Loads(r.uses[i]))
      continue;
    hipFuncAttributes attributes{};
    if (const auto status = hipFuncGetAttributes(&attributes, r.kernels[i]);
        status != hipSuccess)
      return status;
  }
  return hipSuccess;
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECTS_HPP_
