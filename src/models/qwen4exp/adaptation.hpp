#ifndef GUFO_MODELS_QWEN4EXP_ADAPTATION_HPP_
#define GUFO_MODELS_QWEN4EXP_ADAPTATION_HPP_

// The qwen4exp (Qwen4, Flash-Next) AdaptationSchema: every matrix a LoRA can
// name, in llama.cpp GGUF tensor names and Hugging Face PEFT module paths,
// with the routes that carry a runtime hook marked adaptable.

#include <memory>

#include "src/core/adapt/schema.hpp"
#include "src/models/qwen4exp/config.hpp"

namespace gufo::models::qwen4exp {

/// Roles the executor adds a LoRA delta after (Executor::AfterMatrix): the
/// output head (AR head, MTP draft head and its draft-vocabulary prefix).
/// Every other matrix is listed but refused at load until its hook lands.
[[nodiscard]] bool LoraHooked(adapt::MatrixRole role) noexcept;

/// The schema of a loaded configuration. `exl3` marks the Hadamard-rotated
/// input basis of EXL3 linears (the head reads plain rows either way).
[[nodiscard]] std::shared_ptr<const adapt::AdaptationSchema>
AdaptationSchemaFor(const Config& config, bool exl3);

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_ADAPTATION_HPP_
