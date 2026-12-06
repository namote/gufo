#ifndef GUFO_MODELS_QWEN4EXP_ADAPTATION_HPP_
#define GUFO_MODELS_QWEN4EXP_ADAPTATION_HPP_

// The qwen4exp (Qwen4, Flash-Next) AdaptationSchema: every matrix a LoRA can
// name, in llama.cpp GGUF tensor names and Hugging Face PEFT module paths,
// with the routes that carry a runtime hook marked adaptable.

#include <memory>

#include "src/core/adapt/schema.hpp"
#include "src/models/qwen4exp/config.hpp"

namespace gufo::models::qwen4exp {

/// Roles the executor adds a LoRA delta after (the projection plan and the
/// head hooks) for a GGUF (`exl3` false) or EXL3 model: the output head
/// (AR, MTP draft head, draft-vocabulary prefix), attention q/k/v/o and the
/// indexer, the linear-attention projections, the router, the shared and
/// routed experts (EXL3 too, through the output-basis fold) and the MTP
/// block's eh_proj. Other matrices are listed but refused at load. `exl3`
/// changes no answer today; it names the format for a route without hooks.
[[nodiscard]] bool LoraHooked(adapt::MatrixRole role, bool exl3) noexcept;

/// The schema of a loaded configuration (`exl3`: an EXL3 model).
[[nodiscard]] std::shared_ptr<const adapt::AdaptationSchema>
AdaptationSchemaFor(const Config& config, bool exl3);

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_ADAPTATION_HPP_
