#pragma once

#include "src/families/qwen/dflash/executor.hpp"
#include "src/models/qwen/hip/executor.hpp"

#if defined(ENGINE_ENABLE_HIP)
namespace gufo::hip {

inline DFlashTargetBinding BindDFlashTarget(
    std::shared_ptr<const QwenGpuModel> model) {
  if (!model)
    return {};
  const auto& config = model->GetConfig();
  const auto& weights = model->GetWeights();
  return {
      .token_embedding = weights.token_embd,
      .output = weights.output,
      .output_rotation = weights.head_in_rotation,
      .hidden_size = config.hidden_size,
      .vocab_size = config.vocab_size,
      .generation_vocab_size = config.generation_vocab_size,
      .num_layers = config.num_layers,
      .owner = model,
      .tokenizer = &model->GetTokenizer(),
  };
}

/// A tied draft head uses the target session's LoRA. The target outlives
/// the draft's proposals.
template<class Draft>
void ShareDraftHeadLora(Draft& draft, const QwenGpuExecutor& target) {
  if (target.GetModel().Loras())
    draft.SetHeadDelta(
        [&target](const float* x, float* logits, std::uint32_t rows,
                  hipStream_t stream) {
          target.AddDraftHeadLora(x, logits, rows, stream);
        },
        [&target] { return target.AdaptsHead(); });
}

}  // namespace gufo::hip
#endif
