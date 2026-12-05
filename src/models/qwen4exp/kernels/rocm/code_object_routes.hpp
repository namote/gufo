#ifndef GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECT_ROUTES_HPP_
#define GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECT_ROUTES_HPP_

// The code objects a model loads at executor creation, from its stored route
// decisions (route_policy.hpp). Kept apart from code_objects.hpp, which the
// C++17 vendored mmq units include and which therefore cannot see the
// route policy.

#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::rocm {

/// `routed_down_q5k`: some layer's routed expert down bank takes
/// route::RoutedDown::kQ5K (route::RoutedWmmaDown of its stored format).
[[nodiscard]] constexpr CodeObjectNeeds CodeObjectNeedsFor(
    const route::RoutePolicy& routes, bool exl3_weights,
    bool routed_down_q5k) noexcept {
  CodeObjectNeeds needs;
  needs.exl3_weights = exl3_weights;
  needs.wmma_prefill_heads16 =
      routes.wmma_prefill == route::WmmaPrefill::kHeads16;
  needs.dense_gemm_qwen4 =
      routes.attention_qkv_epilogue == route::QkvEpilogue::kHeads16 ||
      routes.hc_projection == route::HcProjection::kRowGroup32 ||
      routes.ssm_fused_conv == route::SsmConv::kQwen4 ||
      routes.ssm_out_half == route::SsmOutF16::kRowGroup4;
  needs.routed_down_q5k = routed_down_q5k;
  needs.hc_mixer_hidden2048 =
      routes.fused_hc_mixer == route::FusedHcMixerKernel::kHidden2048Rank256;
  return needs;
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_CODE_OBJECT_ROUTES_HPP_
