#ifndef GUFO_TOKENIZATION_QWEN_CHAT_TEMPLATE_INTERNAL_HPP_
#define GUFO_TOKENIZATION_QWEN_CHAT_TEMPLATE_INTERNAL_HPP_

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/chat_template.hpp"

namespace gufo::tokenization::detail {

struct PromptRenderOverhead {
  std::size_t fixed;
  std::size_t per_message;
  std::size_t per_tool;
};

std::optional<std::size_t> ValidatePromptAndEstimateBytes(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    PromptRenderOverhead overhead, std::size_t byte_limit,
    std::string* error_msg);

/// The Qwen4 formatter behind QwenChatTemplate::Render when
/// `options.family == ChatTemplateFamily::kQwen4`. It reproduces the text of
/// the official encoding_qwen4.py and takes the same output parameters as
/// Render. Every outside pointer is non-null-checked here; Render clears them
/// before dispatching.
[[nodiscard]] std::optional<std::string> RenderQwen4(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options, std::string* error_msg,
    std::vector<std::size_t>* image_offsets, std::size_t* stable_prefix_bytes,
    std::vector<ContentSpan>* content_spans, std::size_t* system_prefix_bytes);

/// The assistant's generated text after the generation prompt, as the Qwen4
/// formatter would replay it for penalties: reasoning and its close (unless
/// thinking is off), then the answer.
[[nodiscard]] std::string Qwen4AssistantContinuationText(
    const ChatMessage& message, const ChatTemplateOptions& options,
    std::vector<ContentSpan>* spans);

}  // namespace gufo::tokenization::detail

#endif  // GUFO_TOKENIZATION_QWEN_CHAT_TEMPLATE_INTERNAL_HPP_
