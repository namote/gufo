// The extension text API (upstream gufo/ext/text.hpp) as this fork spells it:
// aliases of the server's chat request types, plus the scanned tool-call
// records an extension's tool dialect produces. Our fork has no extension
// registry; runners implement gufo::server::TextModelRunner directly. See
// plan/inkling2/I2-DESIGN.md §2.1 and §3.4.
#ifndef GUFO_EXT_TEXT_HPP_
#define GUFO_EXT_TEXT_HPP_

#include <optional>
#include <string>
#include <vector>

#include "src/cli/serve/text_model_runner.hpp"

namespace gufo::ext {

using server::ChatRequest;
using server::TextRunnerToken;
using tokenization::ChatMessage;
using tokenization::ChatRole;
using tokenization::ChatTool;
using ReasoningTags = server::TextModelRunner::ReasoningTags;

struct ScannedToolArgument {
  std::string name;
  std::string value;
  bool is_string{true};
};

struct ScannedToolCall {
  std::string name;
  std::vector<ScannedToolArgument> arguments;
  std::optional<ScannedToolArgument> unfinished;
  bool valid{false};
  bool complete{false};
};

}  // namespace gufo::ext

#endif  // GUFO_EXT_TEXT_HPP_
