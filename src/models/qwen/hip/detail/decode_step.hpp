#ifndef GUFO_MODELS_QWEN_HIP_DETAIL_DECODE_STEP_HPP_
#define GUFO_MODELS_QWEN_HIP_DETAIL_DECODE_STEP_HPP_

#include "src/models/qwen/hip/kvarn_layout.hpp"
#include "src/models/qwen/launch_plan.hpp"

namespace gufo::hip {

class QwenGpuArena;
struct QwenCarry {
  QwenGpuArena& arena;
  unsigned start, rows;
  KvarnPassPlan pass{};
  KvarnPrefillPlan prefill{};
  void Pass();
  void Prefill();
};
}  // namespace gufo::hip

#endif  // GUFO_MODELS_QWEN_HIP_DETAIL_DECODE_STEP_HPP_
