#include "src/models/qwen/sampling_preset.hpp"

#include "src/models/qwen/model_config.hpp"

namespace gufo::models::qwen {

sampling::TextModelPreset SamplingPresetFor(
    tokenization::QwenChatTemplate::Profile profile) noexcept {
  using Profile = tokenization::QwenChatTemplate::Profile;
  switch (profile) {
    case Profile::kQwen38Reasoning:
    case Profile::kQwen4Reasoning:
      return sampling::TextModelPreset::kQwen38;
    case Profile::kLegacyChatMl:
      return sampling::TextModelPreset::kUnspecified;
  }
  return sampling::TextModelPreset::kUnspecified;
}

sampling::TextModelPreset SamplingPresetOf(const core::GgufReader& reader) {
  // A missing template yields the legacy default formatter (or a refusal
  // for artifacts that must carry one), neither of which declares a preset.
  if (!reader.GetMetadataString("tokenizer.chat_template").has_value())
    return sampling::TextModelPreset::kUnspecified;
  const auto chat_template = tokenization::QwenChatTemplate::CreateFromGguf(
      reader, nullptr, RequiresPinnedChatTemplate(reader));
  return chat_template != nullptr
             ? SamplingPresetFor(chat_template->GetProfile())
             : sampling::TextModelPreset::kUnspecified;
}

}  // namespace gufo::models::qwen
