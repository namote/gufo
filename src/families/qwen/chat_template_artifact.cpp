#include "src/core/gguf_reader.hpp"
#include "src/families/qwen/chat_template.hpp"

namespace gufo::tokenization {
namespace {

bool IsQwenExpArchitecture(const core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture") == "qwen4exp";
}

// An artifact that says it is Qwen4: the architecture `qwen4exp` is shared
// with Qwen3.8-Flash-Next, whose tokenizer is "qwen35" and whose name says
// Qwen3.8.
bool IsQwen4Artifact(const core::GgufReader& reader) {
  if (!IsQwenExpArchitecture(reader))
    return false;
  if (reader.GetMetadataString("tokenizer.ggml.pre") == "qwen4")
    return true;
  const auto name = reader.GetMetadataString("general.name");
  return name.has_value() && name->find("Qwen4") != std::string_view::npos;
}

bool IsQwen38Artifact(const core::GgufReader& reader) {
  const auto name = reader.GetMetadataString("general.name");
  return name.has_value() && name->find("Qwen3.8") != std::string_view::npos;
}

}  // namespace

std::unique_ptr<QwenChatTemplate> QwenChatTemplate::CreateFromGguf(
    const core::GgufReader& reader, std::string* error_msg,
    bool require_qwen38_template) {
  auto template_str = reader.GetMetadataString("tokenizer.chat_template");
  const bool qwen4_artifact = IsQwen4Artifact(reader);
  const bool qwen38_artifact =
      require_qwen38_template || IsQwen38Artifact(reader);
  if (!template_str.has_value() || template_str->empty()) {
    if (qwen4_artifact || qwen38_artifact || IsQwenExpArchitecture(reader)) {
      if (error_msg != nullptr) {
        *error_msg = std::string(qwen4_artifact    ? "Qwen4"
                                 : qwen38_artifact ? "Qwen3.8"
                                                   : "qwen4exp") +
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
  // A pinned Qwen4 template belongs to a Qwen4 artifact and the reverse;
  // every other pairing would format prompts with the wrong family.
  if ((qwen4_artifact || profile == Profile::kQwen4Reasoning) &&
      !(qwen4_artifact && profile == Profile::kQwen4Reasoning)) {
    if (error_msg != nullptr) {
      *error_msg =
          qwen4_artifact
              ? "Qwen4 GGUF chat template SHA-256 is not a recognized pinned "
                "version: " +
                    std::string(formatter->GetTemplateSha256())
              : "GGUF carries the pinned Qwen4 chat template but does not "
                "identify as Qwen4 (qwen4exp with tokenizer.ggml.pre "
                "'qwen4' or a general.name containing 'Qwen4')";
    }
    return nullptr;
  }
  // The other qwen4exp artifact is Qwen3.8-Flash-Next. An unrecognized
  // template there would silently get the Qwen3.8 formatter.
  if (IsQwenExpArchitecture(reader) && profile == Profile::kLegacyChatMl) {
    if (error_msg != nullptr) {
      *error_msg =
          "qwen4exp GGUF chat template SHA-256 is not a recognized pinned "
          "Qwen3.8 or Qwen4 version: " +
          std::string(formatter->GetTemplateSha256());
    }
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
                                            std::string* error_msg,
                                            bool require_qwen38_template) {
  if (!require_qwen38_template && !IsQwen38Artifact(reader) &&
      !IsQwen4Artifact(reader) && !IsQwenExpArchitecture(reader)) {
    return true;
  }
  return CreateFromGguf(reader, error_msg, require_qwen38_template) != nullptr;
}

}  // namespace gufo::tokenization
