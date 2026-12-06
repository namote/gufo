#ifndef GUFO_MODELS_QWEN_HIP_OUTPUT_HEAD_HPP_
#define GUFO_MODELS_QWEN_HIP_OUTPUT_HEAD_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/quant/exl3/reference.hpp"
#include "src/models/qwen/launch_plan.hpp"

namespace gufo::hip {

struct QwenTerms;
// The final prompt row, single-token decode and quality probes share these
// same bound norm and projection families.
struct QwenOutputRow {
  const models::QwenModelWeights& weights;
  const float* hidden;
  float *normed, *logits;
  hipStream_t stream;
  const quant::exl3::ReferenceScratch* exl3;
  const QwenTerms* terms{};
  float* plain{};
  unsigned* sampled{};
  std::span<float> scratch{};
  void Run(const models::qwen::TextProgram&) const;
  static models::qwen::TextProgram Bind(const models::QwenModelWeights&,
                                        bool prefill, bool sample,
                                        bool adapted);
};
}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_OUTPUT_HEAD_HPP_
