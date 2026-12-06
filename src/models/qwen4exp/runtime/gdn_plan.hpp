#ifndef GUFO_MODELS_QWEN4EXP_RUNTIME_GDN_PLAN_HPP_
#define GUFO_MODELS_QWEN4EXP_RUNTIME_GDN_PLAN_HPP_

#include "src/core/text/launch_plan.hpp"

namespace gufo::models::qwen4exp {

enum class GdnInput { kReady, kPacked, kConvolved, kGroup, kSeparate };
enum class GdnAlpha { kReady, kMain, kSide, kFused };

// Each stage supplies a bound family launch (or its name in the CPU test).
// The recurrence and output projection share the epilogue buffers chosen
// for this pass. Only the side alpha/beta projection needs an explicit join.
template<class Kernel>
struct GdnKernels {
  Kernel alpha_side, half_input, convolve, packed, grouped, quantize, qkv, gate,
      prefetch, alpha_main, input_terms, recurrence, output;
};
template<class Kernel, class Emit>
void BuildGdnPlan(GdnInput input, GdnAlpha alpha, bool terms, bool output,
                  const GdnKernels<Kernel>& k, Emit emit) {
  using core::plan::Lane;
  if (alpha == GdnAlpha::kSide)
    emit(k.alpha_side, Lane::kSide);
  switch (input) {
    case GdnInput::kReady:
      break;
    case GdnInput::kConvolved:
      emit(k.half_input);
      emit(k.convolve);
      break;
    case GdnInput::kPacked:
      emit(k.packed);
      break;
    case GdnInput::kGroup:
      emit(k.grouped);
      break;
    case GdnInput::kSeparate:
      emit(k.quantize);
      emit(k.qkv);
      emit(k.gate);
      break;
  }
  if (output)
    emit(k.prefetch);
  if (alpha == GdnAlpha::kMain)
    emit(k.alpha_main);
  if (terms && input != GdnInput::kReady)
    emit(k.input_terms);
  emit(k.recurrence, Lane::kMain, alpha == GdnAlpha::kSide);
  if (output)
    emit(k.output);
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_RUNTIME_GDN_PLAN_HPP_
