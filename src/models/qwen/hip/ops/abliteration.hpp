#ifndef GUFO_MODELS_QWEN_HIP_OPS_ABLITERATION_HPP_
#define GUFO_MODELS_QWEN_HIP_OPS_ABLITERATION_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/adapt/abliteration.hpp"
#include "src/core/text/launch_plan.hpp"

namespace gufo::hip {

struct RecurrentSequence;
using QwenBatchSequence = RecurrentSequence;
struct QwenAbliterationBatch {
  const QwenBatchSequence* sequences{};
  const float* uniform{};
  std::uint32_t count{};  ///< sequence count, or row count for uniform settings
  static QwenAbliterationBatch From(std::span<const QwenBatchSequence> host,
                                    const QwenBatchSequence* device,
                                    bool residual);
};

/// Bound at model load. Both the direction-removal and steering terms read
/// the per-row direction weights and rescale mode from the device descriptor.
class QwenAbliterationPlan {
public:
  QwenAbliterationPlan(const float* directions, unsigned layers,
                       unsigned hidden);
  void Run(float* y, QwenAbliterationBatch batch, unsigned layer,
           adapt::AbliterationPoint point, unsigned rows,
           hipStream_t stream) const;
  void Run(float* y, const float* settings, unsigned layer,
           adapt::AbliterationPoint point, unsigned rows,
           hipStream_t stream) const {
    Run(y, {nullptr, settings, settings ? rows : 0}, layer, point, rows,
        stream);
  }

private:
  const float* directions_;
  unsigned layers_, hidden_;
  std::vector<core::plan::BoundLaunch> program_;
};

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_OPS_ABLITERATION_HPP_
