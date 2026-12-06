#ifndef GUFO_MODELS_QWEN_SAMPLING_PRESET_HPP_
#define GUFO_MODELS_QWEN_SAMPLING_PRESET_HPP_

#include "src/core/gguf_reader.hpp"
#include "src/core/text_sampling_defaults.hpp"
#include "src/families/qwen/chat_template.hpp"

namespace gufo::models::qwen {

/// The sampling preset a Qwen chat template profile declares: the pinned
/// Qwen3.8 and Qwen4 reasoning templates take the Qwen3.8 recommended
/// sampling; the legacy ChatML formatter keeps the caller's configuration.
[[nodiscard]] sampling::TextModelPreset SamplingPresetFor(
    tokenization::QwenChatTemplate::Profile profile) noexcept;

/// The preset a Qwen GGUF artifact declares through its chat template;
/// kUnspecified when the artifact carries no usable template.
[[nodiscard]] sampling::TextModelPreset SamplingPresetOf(
    const core::GgufReader& reader);

}  // namespace gufo::models::qwen

#endif  // GUFO_MODELS_QWEN_SAMPLING_PRESET_HPP_
