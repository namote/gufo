#ifndef GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECTS_HPP_
#define GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECTS_HPP_

// HIP loads a translation unit's code object on the first launch of any of
// its kernels. This model family's kernels span multiple translation units, so
// the first decode token and the first draft pass of a process otherwise pay
// for the ones prefill did not touch (40 ms of launch stalls in Qwen4's first
// request). Every kernel translation unit under kernels/rocm/ registers one
// of its kernels here, and the executor loads the ones its weights and routes
// use once at creation (LoadCodeObjects). Kernels of other libraries
// (gufo_core's EXL3 GEMV, hipBLAS/hipBLASLt) still load on first use.

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::models::qwen4exp::rocm {

namespace code_objects {

inline constexpr std::size_t kCapacity = 64;

/// Must stay a literal type with constant member initializers: the registry
/// below is then constant-initialized, so registration during static
/// initialization of any translation unit finds it ready.
struct Registry {
  const void* kernels[kCapacity]{};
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
  explicit CodeObjectAnchor(void (*kernel)(Args...)) noexcept {
    auto& r = code_objects::registry;
    if (r.count < code_objects::kCapacity) {
      r.kernels[r.count++] = reinterpret_cast<const void*>(kernel);
    } else {
      r.overflow = true;
    }
  }
};

/// Loads the registered code objects, on the current device.
/// HIP resolves a kernel's code object when its attributes are first
/// queried, as on its first launch, without launching anything.
inline hipError_t LoadCodeObjects() noexcept {
  const auto& r = code_objects::registry;
  if (r.overflow)
    return hipErrorInvalidValue;
  for (std::size_t i = 0; i < r.count; ++i) {
    hipFuncAttributes attributes{};
    if (const auto status = hipFuncGetAttributes(&attributes, r.kernels[i]);
        status != hipSuccess)
      return status;
  }
  return hipSuccess;
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECTS_HPP_
