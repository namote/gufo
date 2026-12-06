#ifndef GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECT_ROUTES_HPP_
#define GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECT_ROUTES_HPP_

// The code objects a model loads at executor creation, from its stored route
// decisions (route_policy.hpp).

#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::rocm {

[[nodiscard]] constexpr CodeObjectNeeds CodeObjectNeedsFor(
    const route::RoutePolicy& routes, bool exl3_weights) noexcept {
  CodeObjectNeeds needs;
  needs.exl3_weights = exl3_weights;
  needs.wmma_prefill_heads16 =
      routes.wmma_prefill == route::WmmaPrefill::kHeads16;
  return needs;
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECT_ROUTES_HPP_
