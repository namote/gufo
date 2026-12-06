// The extension text API (upstream gufo/ext/text.hpp) as this fork spells it:
// aliases of the server's chat request types, plus the scanned tool-call
// records an extension's tool dialect produces. Our fork has no extension
// registry; runners implement gufo::server::TextModelRunner directly.
#ifndef GUFO_EXT_TEXT_HPP_
#define GUFO_EXT_TEXT_HPP_

#include <optional>
#include <string>
#include <vector>

#include "src/core/chat/tool_dialect.hpp"
#include "src/core/text/text_model_runner.hpp"

namespace gufo::ext {

using server::ChatRequest;
using server::TextRunnerToken;
using tokenization::ChatMessage;
using tokenization::ChatRole;
using tokenization::ChatTool;
using ReasoningTags = server::TextModelRunner::ReasoningTags;

using tokenization::ScannedToolCall;
using ScannedToolArgument = tokenization::ChatMessage::ToolArgument;

}  // namespace gufo::ext

#endif  // GUFO_EXT_TEXT_HPP_
