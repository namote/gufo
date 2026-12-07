#include "src/core/gguf_reader.hpp"
#include "src/families/qwen/chat_template.hpp"

namespace gufo::tokenization {
namespace {

bool IsQwenExpArchitecture(const core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture") == "qwen4exp";
}

bool DeclaresReasoningTemplate(std::optional<std::string_view> source) {
  return source && source->find("preserve_thinking") != std::string_view::npos;
}

}  // namespace

std::unique_ptr<QwenChatTemplate> QwenChatTemplate::CreateFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  auto template_str = reader.GetMetadataString("tokenizer.chat_template");
  const bool qwen4exp = IsQwenExpArchitecture(reader);
  const bool qwen4_tokenizer =
      qwen4exp && reader.GetMetadataString("tokenizer.ggml.pre") == "qwen4";
  const bool qwen38_artifact =
      !qwen4exp && DeclaresReasoningTemplate(template_str);
  if (!template_str.has_value() || template_str->empty()) {
    if (qwen4exp) {
      if (error_msg != nullptr) {
        *error_msg = std::string(qwen4_tokenizer ? "Qwen4" : "qwen4exp") +
                     " GGUF is missing tokenizer.chat_template metadata";
      }
      return nullptr;
    }
    if (error_msg != nullptr) {
      *error_msg =
          "GGUF metadata missing 'tokenizer.chat_template', using default "
          "ChatML template";
    }
    return CreateDefault();
  }
  auto formatter = CreateDefault(*template_str);
  const Profile profile = formatter->GetProfile();
  if ((qwen4_tokenizer && profile != Profile::kQwen4Reasoning) ||
      (!qwen4exp && profile == Profile::kQwen4Reasoning)) {
    if (error_msg != nullptr)
      *error_msg =
          qwen4_tokenizer
              ? "Qwen4 GGUF chat template SHA-256 is not a recognized pinned "
                "version: " +
                    std::string(formatter->GetTemplateSha256())
              : "The pinned Qwen4 chat template requires qwen4exp metadata";
    return nullptr;
  }
  if (qwen4exp && profile == Profile::kLegacyChatMl) {
    if (error_msg != nullptr)
      *error_msg =
          "qwen4exp GGUF chat template SHA-256 is not a recognized pinned "
          "Qwen3.8 or Qwen4 version: " +
          std::string(formatter->GetTemplateSha256());
    return nullptr;
  }
  if (qwen38_artifact && profile != Profile::kQwen38Reasoning) {
    if (error_msg != nullptr) {
      *error_msg =
          "Qwen3.8 GGUF chat template SHA-256 is not a recognized pinned "
          "version: " +
          std::string(formatter->GetTemplateSha256());
    }
    return nullptr;
  }
  return formatter;
}

bool QwenChatTemplate::ValidateGgufTemplate(const core::GgufReader& reader,
                                            std::string* error_msg) {
  if (!DeclaresReasoningTemplate(
          reader.GetMetadataString("tokenizer.chat_template")) &&
      !IsQwenExpArchitecture(reader))
    return true;
  return CreateFromGguf(reader, error_msg) != nullptr;
}

}  // namespace gufo::tokenization
