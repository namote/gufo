#ifndef GUFO_MODELS_QWEN_HIP_DETAIL_DECODE_STEP_HPP_
#define GUFO_MODELS_QWEN_HIP_DETAIL_DECODE_STEP_HPP_

#include <cstdint>

#include "src/families/qwen/tokenizer.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"
#include "src/models/qwen/vision/device_input.hpp"

namespace gufo::models {
struct QwenModelWeights;
}  // namespace gufo::models

namespace gufo::hip {

class QwenGpuArena;
struct QwenTerms;
class QwenAbliterationPlan;
struct QwenExecutionPolicy;

/// Emits pure decode route decisions before entering graph capture. This must
/// never be called from the capture callback.
void EmitDecodeRouteTelemetry(const models::QwenModelWeights& weights,
                              const QwenExecutionPolicy& policy);

/// Runs one graph-capture-safe decode layer stack using stable arena storage.
/// `recurrent_state` is the pass's QwenGpuArena::BeginRecurrentWrite result;
/// a captured graph bakes its pointers, so the graph key must carry
/// QwenGpuArena::RecurrentIoIdentity. `abliteration_settings` (the session's
/// device settings, null OFF) projects its row of `abliteration_directions`
/// out of each attention/GDN and MLP writer output before its residual add;
/// the graph key must distinguish ON from OFF. `abliteration_residual` (only
/// with settings whose residual strengths are not all zero) also projects the
/// residual after each layer's MLP add; the graph key must distinguish it as
/// well. The kernels read the settings at run time, so their values need no
/// graph key. `lora` (null or inactive: OFF) adds the session's LoRA deltas
/// after every adapted matrix and takes the routes that materialise their
/// inputs and outputs; the graph key must carry the session's adapted
/// matrices, and `lora_plain` is the session's plain head-row scratch.
void ExecuteDecodeStep(QwenGpuArena& arena,
                       const models::QwenModelWeights& weights,
                       const QwenExecutionPolicy& policy,
                       tokenization::TokenId token_id, std::uint32_t pos,
                       bool compute_logits,
                       QwenRecurrentStateIo recurrent_state,
                       models::qwen::vision::DeviceInput* image_input = nullptr,
                       std::uint32_t kvarn_groups = 0,
                       const float* abliteration_settings = nullptr,
                       const QwenAbliterationPlan* row_terms = nullptr,
                       bool abliteration_residual = false,
                       const QwenTerms* lora = nullptr,
                       float* lora_plain = nullptr);

}  // namespace gufo::hip

#endif  // GUFO_MODELS_QWEN_HIP_DETAIL_DECODE_STEP_HPP_
