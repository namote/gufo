// Qwen4 chat formatter. The expected strings are the output of the official
// encoding_qwen4.py (Qwen/Qwen4-35B-A3B, `render_string`) for the same
// conversations; they are not derived from this repository's constants.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/families/qwen/chat_template.hpp"
#include "src/families/qwen/control_tokens.hpp"
#include "src/families/qwen/tokenizer.hpp"

using gufo::ReasoningEffort;
using gufo::ReasoningOptions;
using gufo::tokenization::ChatMessage;
using gufo::tokenization::ChatRole;
using gufo::tokenization::ChatTemplateFamily;
using gufo::tokenization::ChatTemplateOptions;
using gufo::tokenization::ChatTool;
using gufo::tokenization::ContentSpan;
using gufo::tokenization::QwenChatTemplate;
using gufo::tokenization::QwenReasoningEffort;

namespace {

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

void ExpectText(const std::optional<std::string>& actual,
                const std::string& expected, std::string_view name) {
  if (!actual.has_value() || *actual != expected) {
    std::cerr << "Assertion failed: " << name << "\n--- expected\n"
              << expected << "\n--- actual\n"
              << actual.value_or("<no value>") << "\n";
    std::exit(1);
  }
}

std::string ReadText(std::string_view path) {
  std::ifstream input(std::string(path), std::ios::binary);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

// Same in-memory GGUF builder as chat_template_test.cpp.
class GgufBuilder {
public:
  GgufBuilder() {
    const char magic[4] = {'G', 'G', 'U', 'F'};
    AppendBytes(magic, 4);
    AppendPod(static_cast<std::uint32_t>(3));
    AppendPod(static_cast<std::uint64_t>(0));
    metadata_count_pos_ = buffer_.size();
    AppendPod(static_cast<std::uint64_t>(0));
  }

  GgufBuilder& Add(std::string_view key, std::string_view val) {
    AppendString(key);
    AppendPod(static_cast<std::uint32_t>(gufo::core::GgufValueType::kString));
    AppendString(val);
    metadata_count_++;
    return *this;
  }

  std::vector<std::uint8_t> Build() {
    std::memcpy(buffer_.data() + metadata_count_pos_, &metadata_count_,
                sizeof(metadata_count_));
    const std::size_t rem = buffer_.size() % 32;
    if (rem != 0)
      buffer_.resize(buffer_.size() + (32 - rem), 0);
    return buffer_;
  }

private:
  void AppendBytes(const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    buffer_.insert(buffer_.end(), p, p + len);
  }
  template<typename T>
  void AppendPod(T val) {
    AppendBytes(&val, sizeof(T));
  }
  void AppendString(std::string_view s) {
    AppendPod(static_cast<std::uint64_t>(s.size()));
    AppendBytes(s.data(), s.size());
  }

  std::vector<std::uint8_t> buffer_;
  std::size_t metadata_count_pos_{0};
  std::uint64_t metadata_count_{0};
};

// effort: "xhigh" / "high" / "low" / "" (unset) / "off".
ChatTemplateOptions Q4(std::string_view effort = "", bool preserve = true,
                       bool generation = true) {
  ChatTemplateOptions options;
  options.family = ChatTemplateFamily::kQwen4;
  options.add_generation_prompt = generation;
  options.preserve_thinking = preserve;
  options.reasoning_effort = effort == "xhigh" ? QwenReasoningEffort::kXHigh
                             : effort == "low" ? QwenReasoningEffort::kLow
                                               : QwenReasoningEffort::kHigh;
  options.enable_thinking = effort != "off";
  return options;
}

ChatMessage User(std::string text) {
  return {ChatRole::kUser, std::move(text)};
}

ChatMessage Assistant(std::string content, std::string thought = {}) {
  return {ChatRole::kAssistant, std::move(content), "", std::move(thought)};
}

ChatMessage ToolResult(std::string id, std::string content) {
  ChatMessage message{ChatRole::kTool, std::move(content)};
  message.tool_call_id = std::move(id);
  return message;
}

ChatTool Weather() {
  ChatTool tool;
  tool.name = "get_weather";
  tool.definition_json =
      "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
      "\"description\":\"Get weather \xec\xa1\xb0\xed\x9a\x8c \\\"now\\\"\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":"
      "\"string\"},\"days\":{\"type\":\"integer\"}},\"required\":[\"city\"]}}}";
  return tool;
}

ChatMessage::ToolCall Call(std::string id,
                           std::vector<ChatMessage::ToolArgument> arguments) {
  return {.id = std::move(id),
          .name = "get_weather",
          .arguments = std::move(arguments)};
}

std::optional<std::string> Render(std::span<const ChatMessage> messages,
                                  const ChatTemplateOptions& options,
                                  std::span<const ChatTool> tools = {}) {
  std::string error;
  auto rendered = QwenChatTemplate::Render(messages, tools, options, &error);
  if (!rendered)
    std::cerr << "render error: " << error << "\n";
  return rendered;
}

void TestRenderedGoldens() {
  // plain_default
  const std::string plain_default =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n"
      "Hello<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // effort_xhigh
  const std::string effort_xhigh =
      "<|im_start|>system\n"
      "Reasoning effort is set to xhigh.<|im_end|>\n"
      "<|im_start|>user\n"
      "Hello<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // effort_low
  const std::string effort_low =
      "<|im_start|>system\n"
      "Reasoning effort is set to low.<|im_end|>\n"
      "<|im_start|>user\n"
      "Hello<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // effort_off
  const std::string effort_off =
      "<|im_start|>system\n"
      "Reasoning effort is set to off.<|im_end|>\n"
      "<|im_start|>user\n"
      "Hello<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think>";
  // thinking_false
  const std::string thinking_false =
      "<|im_start|>system\n"
      "Reasoning effort is set to off.<|im_end|>\n"
      "<|im_start|>user\n"
      "Hello<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think>";
  // system_user_text
  const std::string system_user_text =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>system\n"
      "Be brief.<|im_end|>\n"
      "<|im_start|>user\n"
      "Hi<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // multi_preserve
  const std::string multi_preserve =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n"
      "Q1<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>think one</think>A1<|im_end|>\n"
      "<|im_start|>user\n"
      "Q2<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // multi_no_preserve
  const std::string multi_no_preserve =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n"
      "Q1<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think>A1<|im_end|>\n"
      "<|im_start|>user\n"
      "Q2<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // multi_off_history
  const std::string multi_off_history =
      "<|im_start|>system\n"
      "Reasoning effort is set to off.<|im_end|>\n"
      "<|im_start|>user\n"
      "Q1<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>think one</think>A1<|im_end|>\n"
      "<|im_start|>user\n"
      "Q2<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think>";
  // tools_text
  const std::string tools_text =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.\n"
      "\n"
      "# Tools\n"
      "\n"
      "You may call one or more functions to assist with the user query.\n"
      "\n"
      "You are provided with function signatures within <tools></tools> XML "
      "tags:\n"
      "<tools>\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
      "\"description\": \"Get weather 조회 \\\"now\\\"\", \"parameters\": "
      "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": "
      "\"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": "
      "[\"city\"]}}}\n"
      "</tools>\n"
      "\n"
      "If you choose to call a function, use exactly this format:\n"
      "<tool_call>\n"
      "<function={function-name}>\n"
      "<parameter={parameter-name}>\n"
      "{parameter-value}\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>user\n"
      "Weather in Paris?<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // tools_system
  const std::string tools_system =
      "<|im_start|>system\n"
      "Reasoning effort is set to low.\n"
      "\n"
      "# Tools\n"
      "\n"
      "You may call one or more functions to assist with the user query.\n"
      "\n"
      "You are provided with function signatures within <tools></tools> XML "
      "tags:\n"
      "<tools>\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
      "\"description\": \"Get weather 조회 \\\"now\\\"\", \"parameters\": "
      "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": "
      "\"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": "
      "[\"city\"]}}}\n"
      "</tools>\n"
      "\n"
      "If you choose to call a function, use exactly this format:\n"
      "<tool_call>\n"
      "<function={function-name}>\n"
      "<parameter={parameter-name}>\n"
      "{parameter-value}\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>system\n"
      "Be brief.<|im_end|>\n"
      "<|im_start|>user\n"
      "Weather?<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // tool_round
  const std::string tool_round =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.\n"
      "\n"
      "# Tools\n"
      "\n"
      "You may call one or more functions to assist with the user query.\n"
      "\n"
      "You are provided with function signatures within <tools></tools> XML "
      "tags:\n"
      "<tools>\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
      "\"description\": \"Get weather 조회 \\\"now\\\"\", \"parameters\": "
      "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": "
      "\"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": "
      "[\"city\"]}}}\n"
      "</tools>\n"
      "\n"
      "If you choose to call a function, use exactly this format:\n"
      "<tool_call>\n"
      "<function={function-name}>\n"
      "<parameter={parameter-name}>\n"
      "{parameter-value}\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>user\n"
      "Weather in Paris?<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>need weather</think>Let me check.<tool_call>\n"
      "<function=get_weather>\n"
      "<parameter=city>\n"
      "Paris\n"
      "</parameter>\n"
      "<parameter=days>\n"
      "3\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>tool\n"
      "Sunny\n"
      "<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // tool_round_no_preserve
  const std::string tool_round_no_preserve =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.\n"
      "\n"
      "# Tools\n"
      "\n"
      "You may call one or more functions to assist with the user query.\n"
      "\n"
      "You are provided with function signatures within <tools></tools> XML "
      "tags:\n"
      "<tools>\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
      "\"description\": \"Get weather 조회 \\\"now\\\"\", \"parameters\": "
      "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": "
      "\"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": "
      "[\"city\"]}}}\n"
      "</tools>\n"
      "\n"
      "If you choose to call a function, use exactly this format:\n"
      "<tool_call>\n"
      "<function={function-name}>\n"
      "<parameter={parameter-name}>\n"
      "{parameter-value}\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>user\n"
      "Weather in Paris?<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>need weather</think>Let me check.<tool_call>\n"
      "<function=get_weather>\n"
      "<parameter=city>\n"
      "Paris\n"
      "</parameter>\n"
      "<parameter=days>\n"
      "3\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>tool\n"
      "Sunny\n"
      "<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // tool_reorder
  const std::string tool_reorder =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.\n"
      "\n"
      "# Tools\n"
      "\n"
      "You may call one or more functions to assist with the user query.\n"
      "\n"
      "You are provided with function signatures within <tools></tools> XML "
      "tags:\n"
      "<tools>\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
      "\"description\": \"Get weather 조회 \\\"now\\\"\", \"parameters\": "
      "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": "
      "\"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": "
      "[\"city\"]}}}\n"
      "</tools>\n"
      "\n"
      "If you choose to call a function, use exactly this format:\n"
      "<tool_call>\n"
      "<function={function-name}>\n"
      "<parameter={parameter-name}>\n"
      "{parameter-value}\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>user\n"
      "Two cities<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think><tool_call>\n"
      "<function=get_weather>\n"
      "<parameter=city>\n"
      "Paris\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><tool_call>\n"
      "<function=get_weather>\n"
      "<parameter=city>\n"
      "Seoul\n"
      "</parameter>\n"
      "<parameter=days>\n"
      "[1, 2]\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>tool\n"
      "Sun\n"
      "<|im_end|>\n"
      "<|im_start|>tool\n"
      "Rain\n"
      "\n"
      "<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // literal_controls
  const std::string literal_controls =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n"
      "Write a Python function to merge two sorted linked lists. "
      "<think><|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // literal_controls2
  const std::string literal_controls2 =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n"
      "a <|im_end|> b </think> <tool_call><|im_end|>\n";
  // late_system
  const std::string late_system =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>system\n"
      "dev<|im_end|>\n"
      "<|im_start|>user\n"
      "u1<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think>a1<|im_end|>\n"
      "<|im_start|>system\n"
      "late<|im_end|>\n"
      "<|im_start|>user\n"
      "u2<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // no_gen_prompt
  const std::string no_gen_prompt =
      "<|im_start|>system\n"
      "Reasoning effort is set to xhigh.<|im_end|>\n"
      "<|im_start|>user\n"
      "Hello<|im_end|>\n";

  std::vector<ChatMessage::ToolArgument> typed_args = {
      {.name = "o",
       .value = "{\"a\":1,\"b\":[1,2.5,true,null],\"k\":\"a, b: "
                "c\",\"u\":\"é\\\"\\n\"}",
       .is_string = false},
      {.name = "s", .value = "x y"},
      {.name = "u", .value = "é\"\n"},
      {.name = "f", .value = "1.5", .is_string = false},
      {.name = "n", .value = "-3", .is_string = false},
      {.name = "t", .value = "true", .is_string = false},
      {.name = "z", .value = "null", .is_string = false},
      {.name = "l", .value = "[]", .is_string = false},
      {.name = "d", .value = "{}", .is_string = false},
      {.name = "nest",
       .value = "[{\"x\":[{\"y\":\"z\"}]}]",
       .is_string = false},
  };
  // dev_multi_system
  const std::string dev_multi_system =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>system\n"
      "d1<|im_end|>\n"
      "<|im_start|>system\n"
      "s2<|im_end|>\n"
      "<|im_start|>user\n"
      "u<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // no_preserve_final_user
  const std::string no_preserve_final_user =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n"
      "Q1<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think>A1<|im_end|>\n"
      "<|im_start|>user\n"
      "Q2<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think>A2<|im_end|>\n"
      "<|im_start|>user\n"
      "Q3<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // parallel_reorder
  const std::string parallel_reorder =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n"
      "Three<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think><tool_call>\n"
      "<function=get_weather>\n"
      "<parameter=city>\n"
      "A\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><tool_call>\n"
      "<function=get_weather>\n"
      "<parameter=city>\n"
      "B\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><tool_call>\n"
      "<function=get_weather>\n"
      "<parameter=city>\n"
      "C\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>tool\n"
      "Xr\n"
      "<|im_end|>\n"
      "<|im_start|>tool\n"
      "Yr\n"
      "<|im_end|>\n"
      "<|im_start|>tool\n"
      "Zr\n"
      "<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // calls_no_content
  const std::string calls_no_content =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n"
      "go<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>plan</think><tool_call>\n"
      "<function=get_weather>\n"
      "<parameter=city>\n"
      "A\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>tool\n"
      "ok\n"
      "<|im_end|>\n";
  // consecutive_users
  const std::string consecutive_users =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n"
      "one<|im_end|>\n"
      "<|im_start|>user\n"
      "two<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think>r<|im_end|>\n"
      "<|im_start|>user\n"
      "three<|im_end|>\n"
      "<|im_start|>user\n"
      "four<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // empty_turns
  const std::string empty_turns =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>system\n"
      "<|im_end|>\n"
      "<|im_start|>user\n"
      "<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think><|im_end|>\n"
      "<|im_start|>tool\n"
      "\n"
      "<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";
  // typed_arguments
  const std::string typed_arguments =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n"
      "typed<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think></think><tool_call>\n"
      "<function=get_weather>\n"
      "<parameter=o>\n"
      "{\"a\": 1, \"b\": [1, 2.5, true, null], \"k\": \"a, b: c\", \"u\": "
      "\"é\\\"\\n\"}\n"
      "</parameter>\n"
      "<parameter=s>\n"
      "x y\n"
      "</parameter>\n"
      "<parameter=u>\n"
      "é\"\n"
      "\n"
      "</parameter>\n"
      "<parameter=f>\n"
      "1.5\n"
      "</parameter>\n"
      "<parameter=n>\n"
      "-3\n"
      "</parameter>\n"
      "<parameter=t>\n"
      "true\n"
      "</parameter>\n"
      "<parameter=z>\n"
      "null\n"
      "</parameter>\n"
      "<parameter=l>\n"
      "[]\n"
      "</parameter>\n"
      "<parameter=d>\n"
      "{}\n"
      "</parameter>\n"
      "<parameter=nest>\n"
      "[{\"x\": [{\"y\": \"z\"}]}]\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n";
  // tool_without_description
  const std::string tool_without_description =
      "<|im_start|>system\n"
      "Reasoning effort is set to high.\n"
      "\n"
      "# Tools\n"
      "\n"
      "You may call one or more functions to assist with the user query.\n"
      "\n"
      "You are provided with function signatures within <tools></tools> XML "
      "tags:\n"
      "<tools>\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"ping\", "
      "\"parameters\": {\"type\": \"object\", \"properties\": {}}}}\n"
      "</tools>\n"
      "\n"
      "If you choose to call a function, use exactly this format:\n"
      "<tool_call>\n"
      "<function={function-name}>\n"
      "<parameter={parameter-name}>\n"
      "{parameter-value}\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call><|im_end|>\n"
      "<|im_start|>user\n"
      "hi<|im_end|>\n"
      "<|im_start|>assistant\n"
      "<think>";

  const ChatTool weather = Weather();
  const std::vector<ChatTool> tools{weather};
  const std::vector<ChatMessage> hello{User("Hello")};

  ExpectText(Render(hello, Q4()), plain_default,
             "unset effort renders high (reference default)");
  ExpectText(Render(hello, Q4("xhigh")), effort_xhigh, "effort xhigh");
  ExpectText(Render(hello, Q4("low")), effort_low, "effort low");
  ExpectText(Render(hello, Q4("off")), effort_off,
             "effort off closes the think block in the generation prompt");
  ExpectText(Render(hello, Q4("off")), thinking_false,
             "enable_thinking=false equals effort off");
  ExpectText(Render(hello, Q4("xhigh", true, false)), no_gen_prompt,
             "no generation prompt");

  const std::vector<ChatMessage> system_user{{ChatRole::kSystem, "Be brief."},
                                             User("Hi")};
  ExpectText(Render(system_user, Q4()), system_user_text,
             "the system message follows the effort turn as its own turn");

  const std::vector<ChatMessage> history{
      User("Q1"), Assistant(" A1 \n", "  think one \n"), User("Q2")};
  ExpectText(Render(history, Q4()), multi_preserve,
             "preserve_thinking keeps trimmed reasoning of earlier turns");
  ExpectText(Render(history, Q4("", false)), multi_no_preserve,
             "preserve_thinking=false empties the earlier think block");
  ExpectText(Render(history, Q4("off")), multi_off_history,
             "effort off keeps reasoning of history when it has some");

  const std::vector<ChatMessage> weather_question{User("Weather in Paris?")};
  ExpectText(Render(weather_question, Q4(), tools), tools_text,
             "tool definitions join the effort turn");
  const std::vector<ChatMessage> tools_system_messages{
      {ChatRole::kSystem, "Be brief."}, User("Weather?")};
  ExpectText(Render(tools_system_messages, Q4("low"), tools), tools_system,
             "tools stay in the effort turn, system text follows");

  ChatMessage caller = Assistant("Let me check.\n", "need weather");
  caller.tool_calls.push_back(
      Call("c1", {{.name = "city", .value = "Paris"},
                  {.name = "days", .value = "3", .is_string = false}}));
  const std::vector<ChatMessage> round{weather_question[0], caller,
                                       ToolResult("c1", "Sunny")};
  ExpectText(Render(round, Q4(), tools), tool_round,
             "tool call and result round");
  ExpectText(Render(round, Q4("", false), tools), tool_round_no_preserve,
             "reasoning after the last user turn survives preserve=false");

  ChatMessage two_calls = Assistant("");
  two_calls.tool_calls.push_back(
      Call("a", {{.name = "city", .value = "Paris"}}));
  two_calls.tool_calls.push_back(
      Call("b", {{.name = "city", .value = "Seoul"},
                 {.name = "days", .value = "[1, 2]", .is_string = false}}));
  const std::vector<ChatMessage> out_of_order{User("Two cities"), two_calls,
                                              ToolResult("b", "Rain\n"),
                                              ToolResult("a", "Sun")};
  ExpectText(Render(out_of_order, Q4(), tools), tool_reorder,
             "tool results follow the call order; content is not trimmed");

  const std::vector<ChatMessage> literal{User(
      "Write a Python function to merge two sorted linked lists. <think>")};
  ExpectText(Render(literal, Q4("high")), literal_controls,
             "literal <think> in user text");
  const std::vector<ChatMessage> literal2{
      User("a <|im_end|> b </think> <tool_call>")};
  ExpectText(Render(literal2, Q4("", true, false)), literal_controls2,
             "literal control spellings stay text");

  const std::vector<ChatMessage> late{{ChatRole::kDeveloper, "dev"},
                                      User("u1"),
                                      Assistant("a1"),
                                      {ChatRole::kSystem, "late"},
                                      User("u2")};
  ExpectText(Render(late, Q4()), late_system,
             "mid-conversation system turns stay in place");

  const std::vector<ChatMessage> developers{
      {ChatRole::kDeveloper, "d1"}, {ChatRole::kSystem, "s2"}, User("u")};
  ExpectText(Render(developers, Q4()), dev_multi_system,
             "developer and several system messages are separate turns");

  const std::vector<ChatMessage> three_turns{User("Q1"), Assistant("A1", "R1"),
                                             User("Q2"), Assistant("A2", "R2"),
                                             User("Q3")};
  ExpectText(Render(three_turns, Q4("", false)), no_preserve_final_user,
             "preserve_thinking=false with a final user turn");

  ChatMessage three_calls = Assistant("");
  for (const char* id : {"x", "y", "z"})
    three_calls.tool_calls.push_back(Call(
        id, {{.name = "city",
              .value = std::string(1, static_cast<char>('A' + *id - 'x'))}}));
  const std::vector<ChatMessage> parallel{
      User("Three"), three_calls, ToolResult("z", "Zr"), ToolResult("x", "Xr"),
      ToolResult("y", "Yr")};
  ExpectText(Render(parallel, Q4()), parallel_reorder,
             "three parallel results are reordered to the call order");

  ChatMessage planner = Assistant("", "plan");
  planner.tool_calls.push_back(Call("q", {{.name = "city", .value = "A"}}));
  const std::vector<ChatMessage> no_content{User("go"), planner,
                                            ToolResult("q", "ok")};
  ExpectText(Render(no_content, Q4("", true, false)), calls_no_content,
             "a call without content follows the closed think block");

  const std::vector<ChatMessage> users{User("one"), User("two"), Assistant("r"),
                                       User("three"), User("four")};
  ExpectText(Render(users, Q4()), consecutive_users,
             "consecutive user turns stay separate");

  const std::vector<ChatMessage> empties{
      {ChatRole::kSystem, ""}, User(""), Assistant(""), {ChatRole::kTool, ""}};
  ExpectText(Render(empties, Q4()), empty_turns, "empty turns");

  ChatMessage typed = Assistant("");
  typed.tool_calls.push_back(Call("t", typed_args));
  const std::vector<ChatMessage> typed_round{User("typed"), typed};
  ExpectText(Render(typed_round, Q4("", true, false)), typed_arguments,
             "typed arguments render as json.dumps writes them");
  // Server-replayed values are already spaced and are not spaced twice.
  typed.tool_calls[0].arguments[0].value =
      "{\"a\": 1, \"b\": [1, 2.5, true, null], \"k\": \"a, b: c\", "
      "\"u\": \"\xc3\xa9\\\"\\n\"}";
  ExpectText(Render(std::vector<ChatMessage>{User("typed"), typed},
                    Q4("", true, false)),
             typed_arguments, "spaced typed arguments are idempotent");

  ChatTool bare;
  bare.name = "ping";
  bare.parameters_json = "{\"type\":\"object\",\"properties\":{}}";
  const std::vector<ChatTool> bare_tools{bare};
  ExpectText(Render(std::vector<ChatMessage>{User("hi")}, Q4(), bare_tools),
             tool_without_description,
             "a tool without a description omits the key");
}

// The Qwen4 reference README sample, text level: the token-level golden needs
// the 248,320-token vocabulary, which is not part of the repository.
void TestReadmeSample() {
  const std::vector<ChatMessage> messages{User(
      "Write a Python function to merge two sorted linked lists. <think>")};
  ExpectText(Render(messages, Q4("high")),
             "<|im_start|>system\nReasoning effort is set to high."
             "<|im_end|>\n<|im_start|>user\nWrite a Python function to merge "
             "two sorted linked lists. <think><|im_end|>\n"
             "<|im_start|>assistant\n<think>",
             "README sample renders as the reference prints");
}

void TestSpansFrontiersAndImages() {
  const std::vector<ChatMessage> messages{{ChatRole::kSystem, "Be brief."},
                                          User("first <think>"),
                                          Assistant("answer", "reasoning"),
                                          User("second")};
  std::vector<ContentSpan> spans;
  std::size_t stable = 0, system_prefix = 0;
  bool hoisted = true;
  std::string error;
  const auto rendered =
      QwenChatTemplate::Render(messages, {}, Q4(), &error, nullptr, &stable,
                               &spans, &system_prefix, &hoisted);
  Expect(rendered.has_value(), error);
  Expect(!hoisted, "Qwen4 never hoists system turns");
  const auto generation = gufo::tokenization::GenerationPrompt(Q4());
  Expect(generation == "<|im_start|>assistant\n<think>", "generation prompt");
  Expect(rendered->ends_with(generation), "prompt ends with the generation");
  Expect(stable == rendered->size() - generation.size(),
         "the stable conversation ends before the generation prompt");
  const auto effort_end =
      rendered->find("<|im_end|>\n") + std::string_view("<|im_end|>\n").size();
  const auto system_end = rendered->find("<|im_end|>\n", effort_end) +
                          std::string_view("<|im_end|>\n").size();
  Expect(system_prefix == system_end,
         "the shared frontier follows the leading system turns");
  const auto literal = rendered->find("first <think>");
  Expect(std::any_of(spans.begin(), spans.end(),
                     [&](const ContentSpan& span) {
                       return span.offset == literal &&
                              span.size ==
                                  std::string_view("first <think>").size() &&
                              span.isolated;
                     }),
         "user text is an isolated content span");
  for (const auto& span : spans)
    Expect(span.isolated && span.offset + span.size <= rendered->size(),
           "every Qwen4 content span is isolated and in range");

  // Without leading system turns, the effort turn is the shared frontier.
  const std::vector<ChatMessage> plain{User("Hi")};
  Expect(QwenChatTemplate::Render(plain, {}, Q4(), &error, nullptr, nullptr,
                                  nullptr, &system_prefix)
                 .has_value() &&
             system_prefix ==
                 std::string_view("<|im_start|>system\nReasoning effort is "
                                  "set to high.<|im_end|>\n")
                     .size(),
         "effort turn is the frontier");

  // preserve_thinking=false: the stable conversation ends before the first
  // assistant after the last user turn, whose reasoning the next user drops.
  ChatMessage caller = Assistant("", "r");
  caller.tool_calls.push_back(Call("c", {{.name = "city", .value = "Rome"}}));
  const std::vector<ChatMessage> cycle{User("ask"), caller,
                                       ToolResult("c", "x")};
  const auto cycled = QwenChatTemplate::Render(cycle, {}, Q4("", false), &error,
                                               nullptr, &stable);
  Expect(cycled.has_value(), error);
  Expect(cycled->substr(stable).starts_with("<|im_start|>assistant\n<think>r"),
         "a reasoning turn that a new user turn changes is not stable");

  // An image keeps the vision placeholder run as framing around data.
  ChatMessage image = User("Describe");
  image.images.push_back(
      {.offset = 0,
       .bytes = std::make_shared<const std::vector<std::uint8_t>>(
           std::vector<std::uint8_t>{1})});
  std::vector<std::size_t> offsets;
  const std::vector<ChatMessage> with_image{image};
  const auto vision =
      QwenChatTemplate::Render(with_image, {}, Q4(), &error, &offsets);
  Expect(vision.has_value(), error);
  const std::string marker = "<|vision_start|>";
  Expect(
      vision->find(marker + "<|image_pad|><|vision_end|>Describe<|im_end|>") !=
              std::string::npos &&
          offsets.size() == 1 &&
          offsets[0] == vision->find(marker) + marker.size(),
      "image placeholder run");
}

void TestContinueFinalMessage() {
  auto options = Q4("", true, false);
  options.continue_final_message = true;
  std::vector<ChatMessage> messages{User("Hi"), Assistant(" part ", " why ")};
  const std::string header =
      "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>";
  ExpectText(Render(messages, options), header + "why</think> part ",
             "continuation keeps the answer's whitespace, no turn end");
  options.continue_final_reasoning = true;
  ExpectText(Render(messages, options), header + " why  part ",
             "reasoning continuation leaves the think block open");
  options.add_generation_prompt = true;
  Expect(!Render(messages, options),
         "continuation rejects a generation prompt");
}

void TestGenerationPromptAndOptions() {
  using gufo::tokenization::GenerationPrompt;
  using gufo::tokenization::ResolveQwenChatOptions;
  Expect(GenerationPrompt(Q4()) == "<|im_start|>assistant\n<think>",
         "Qwen4 thinking generation prompt");
  Expect(
      GenerationPrompt(Q4("off")) == "<|im_start|>assistant\n<think></think>",
      "Qwen4 off generation prompt");
  Expect(GenerationPrompt(ChatTemplateOptions{}) == GenerationPrompt(true),
         "the default family keeps the Qwen3.8 generation prompt");

  const auto resolve = [](std::optional<ReasoningEffort> effort,
                          std::optional<bool> enabled = std::nullopt) {
    return ResolveQwenChatOptions({.enabled = enabled, .effort = effort}, false,
                                  ChatTemplateFamily::kQwen4);
  };
  Expect(resolve({}).reasoning_effort == QwenReasoningEffort::kHigh &&
             resolve({}).enable_thinking &&
             resolve({}).family == ChatTemplateFamily::kQwen4,
         "Qwen4 defaults to high");
  Expect(resolve(ReasoningEffort::kMinimal).reasoning_effort ==
                 QwenReasoningEffort::kLow &&
             resolve(ReasoningEffort::kLow).reasoning_effort ==
                 QwenReasoningEffort::kLow &&
             resolve(ReasoningEffort::kMedium).reasoning_effort ==
                 QwenReasoningEffort::kHigh &&
             resolve(ReasoningEffort::kHigh).reasoning_effort ==
                 QwenReasoningEffort::kHigh &&
             resolve(ReasoningEffort::kXHigh).reasoning_effort ==
                 QwenReasoningEffort::kXHigh &&
             resolve(ReasoningEffort::kMax).reasoning_effort ==
                 QwenReasoningEffort::kXHigh,
         "Qwen4 effort levels");
  Expect(!resolve({}, false).enable_thinking, "disabled thinking is off");
  // Unchanged Qwen3.8 resolution.
  const auto legacy = ResolveQwenChatOptions({});
  Expect(legacy.family == ChatTemplateFamily::kQwen38 &&
             legacy.reasoning_effort == QwenReasoningEffort::kXHigh,
         "Qwen3.8 default is xhigh");
  Expect(ResolveQwenChatOptions({.effort = ReasoningEffort::kHigh})
                 .reasoning_effort == QwenReasoningEffort::kXHigh,
         "Qwen3.8 maps high to xhigh as before");
}

void TestQwen38OutputUnchanged() {
  const std::vector<ChatMessage> messages{User("Hi")};
  ChatTemplateOptions options;  // default family: Qwen3.8
  ExpectText(
      QwenChatTemplate::Render(messages, options),
      "<|im_start|>system\nReasoning effort is set to xhigh. Please think "
      "carefully through the task, validate key assumptions, consider "
      "plausible alternatives, and prioritize correctness, consistency, and "
      "clarity in the final answer.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
      "<|im_start|>assistant\n<think>\n",
      "Qwen3.8 prompt is unchanged");
  options.enable_thinking = false;
  ExpectText(QwenChatTemplate::Render(messages, options),
             "<|im_start|>user\nHi<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n\n</think>\n\n",
             "Qwen3.8 thinking-off prompt is unchanged");

  // Tools with the Qwen3.8 formatter, spelled out in full.
  ChatTool ping;
  ping.name = "ping";
  ping.definition_json =
      "{\"type\":\"function\",\"function\":{\"name\":\"ping\"}}";
  const std::vector<ChatTool> tools{ping};
  ChatTemplateOptions medium;
  medium.reasoning_effort = QwenReasoningEffort::kMedium;
  std::string error;
  ExpectText(
      QwenChatTemplate::Render(messages, tools, medium, &error),
      "<|im_start|>system\n# Tools\n\nYou have access to the following "
      "functions:\n\n<tools>\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"ping\"}}\n"
      "</tools>\n\nIf you choose to call a function ONLY reply in the "
      "following format with NO suffix:\n\n<tool_call>\n"
      "<function=example_function_name>\n<parameter=example_parameter_1>\n"
      "value_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the "
      "value for the second parameter\nthat can span\nmultiple lines\n"
      "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- "
      "Function calls MUST follow the specified format: an inner "
      "<function=...></function> block must be nested within "
      "<tool_call></tool_call> XML tags\n- Required parameters MUST be "
      "specified\n- You may provide optional reasoning for your function call "
      "in natural language BEFORE the function call, but NOT after\n- If "
      "there is no function call available, answer the question like normal "
      "with your current knowledge and do not tell the user about function "
      "calls\n</IMPORTANT><|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
      "<|im_start|>assistant\n<think>\n",
      "Qwen3.8 tools prompt is unchanged");
}

// A byte vocabulary with the Qwen4 control tokens and merges that cross the
// boundaries between framing and data: "\n\n", "}\n" and ".\n".
constexpr gufo::tokenization::TokenId kThink = 258, kThinkEnd = 259,
                                      kCallOpen = 260, kCallClose = 261,
                                      kBraceNewline = 262, kBlankLine = 263,
                                      kDotNewline = 264;

std::unique_ptr<gufo::tokenization::QwenTokenizer> ToyTokenizer() {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i)
    vocab.emplace_back(1, static_cast<char>(i));
  for (std::string_view token : std::initializer_list<std::string_view>{
           gufo::tokenization::kImStart, gufo::tokenization::kImEnd, "<think>",
           "</think>", "<tool_call>", "</tool_call>", "}\n", "\n\n", ".\n"})
    vocab.emplace_back(token);
  const std::vector<std::string> merges = {"} \n", "\n \n", ". \n"};
  const std::unordered_map<std::string, gufo::tokenization::TokenId> specials =
      {{std::string(gufo::tokenization::kImStart), 256},
       {std::string(gufo::tokenization::kImEnd), 257},
       {"<think>", kThink},
       {"</think>", kThinkEnd},
       {"<tool_call>", kCallOpen},
       {"</tool_call>", kCallClose}};
  std::string error;
  auto tokenizer = gufo::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, merges, specials, &error);
  Expect(tokenizer != nullptr, error);
  return tokenizer;
}

// The reference encoder's segmentation, written out by hand: each segment is
// tokenized on its own, control spellings recognized only in framing.
struct Segment {
  std::string text;
  bool special;
};

std::vector<gufo::tokenization::TokenId> ReferenceIds(
    const gufo::tokenization::QwenTokenizer& tokenizer,
    const std::vector<Segment>& segments) {
  std::vector<gufo::tokenization::TokenId> ids;
  for (const auto& segment : segments) {
    gufo::tokenization::TokenizerOptions options;
    options.add_bos = false;
    options.add_eos = false;
    options.parse_special_tokens = segment.special;
    const auto part = tokenizer.Encode(segment.text, options);
    ids.insert(ids.end(), part.begin(), part.end());
  }
  return ids;
}

void ExpectIds(const gufo::tokenization::QwenTokenizer& tokenizer,
               std::span<const ChatMessage> messages,
               const ChatTemplateOptions& options,
               const std::vector<Segment>& segments,
               std::span<const ChatTool> tools, std::string_view name) {
  const auto actual =
      QwenChatTemplate::RenderAndTokenize(tokenizer, messages, tools, options);
  const auto expected = ReferenceIds(tokenizer, segments);
  if (!actual || *actual != expected) {
    std::cerr << "Assertion failed: " << name << "\n";
    for (const auto* ids : {&expected, actual ? &*actual : &expected}) {
      for (const auto id : *ids)
        std::cerr << id << ' ';
      std::cerr << "\n";
    }
    std::exit(1);
  }
}

void TestTokenLevel() {
  const auto tokenizer = ToyTokenizer();
  const Segment effort_turn_start{"<|im_start|>system\n", true};
  const Segment effort_end{"<|im_end|>\n", true};
  const Segment effort_text{"Reasoning effort is set to high.", false};
  const Segment user_start{"<|im_start|>user\n", true};
  const Segment assistant_gen{"<|im_start|>assistant\n", true};
  const Segment think{"<think>", true};
  const std::vector<Segment> head{effort_turn_start, effort_text, effort_end};

  // The README sample: the user's "<think>" is ordinary text, only the
  // generation prompt ends with the control token.
  const std::string sample_text =
      "Write a Python function to merge two sorted linked lists. <think>";
  const std::vector<ChatMessage> sample{User(sample_text)};
  auto expected = head;
  expected.insert(
      expected.end(),
      {user_start, {sample_text, false}, effort_end, assistant_gen, think});
  ExpectIds(*tokenizer, sample, Q4("high"), expected, {}, "README sample");
  const auto ids =
      QwenChatTemplate::RenderAndTokenize(*tokenizer, sample, Q4("high"));
  Expect(ids && ids->back() == kThink &&
             std::count(ids->begin(), ids->end(), kThink) == 1,
         "only the generation prompt carries the think token");

  // Effort off: both control tokens.
  expected = {effort_turn_start,    {"Reasoning effort is set to off.", false},
              effort_end,           user_start,
              {sample_text, false}, effort_end,
              assistant_gen,        think,
              {"</think>", true}};
  ExpectIds(*tokenizer, sample, Q4("off"), expected, {}, "effort off");

  // An empty tool result: the reference encodes "tool\n" and "\n<|im_end|>\n"
  // apart, so the two newlines never merge; user text keeps its newline.
  const std::vector<ChatMessage> empty_result{
      User("x\n"), {ChatRole::kTool, ""}, User("y.")};
  expected = head;
  expected.insert(expected.end(), {user_start,
                                   {"x\n", false},
                                   effort_end,
                                   {"<|im_start|>tool\n", true},
                                   {"\n<|im_end|>\n", true},
                                   user_start,
                                   {"y.", false},
                                   effort_end,
                                   assistant_gen,
                                   think});
  ExpectIds(*tokenizer, empty_result, Q4(), expected, {}, "empty tool result");
  const auto merged =
      QwenChatTemplate::RenderAndTokenize(*tokenizer, empty_result, Q4());
  Expect(merged && std::count(merged->begin(), merged->end(), kBlankLine) == 0,
         "no merged blank line token around the empty tool result");

  // Tool definitions: schema data, newline framing and the example are
  // separate segments.
  const std::vector<ChatTool> tools{Weather()};
  const std::string schema =
      "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
      "\"description\": \"Get weather \xec\xa1\xb0\xed\x9a\x8c \\\"now\\\"\", "
      "\"parameters\": {\"type\": \"object\", \"properties\": {\"city\": "
      "{\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, "
      "\"required\": [\"city\"]}}}";
  const std::vector<ChatMessage> hi{User("Hi.")};
  expected = {effort_turn_start,
              effort_text,
              {"\n\n", true},
              {"# Tools\n\nYou may call one or more functions to assist with "
               "the user query.\n\nYou are provided with function signatures "
               "within <tools></tools> XML tags:\n<tools>\n",
               true},
              {schema, false},
              {"\n", true},
              {"</tools>\n\nIf you choose to call a function, use exactly "
               "this format:\n",
               true},
              {"<tool_call>\n", true},
              {"<function={function-name}>\n<parameter={parameter-name}>\n"
               "{parameter-value}\n</parameter>\n</function>\n",
               false},
              {"</tool_call>", true},
              effort_end,
              user_start,
              {"Hi.", false},
              effort_end,
              assistant_gen,
              think};
  ExpectIds(*tokenizer, hi, Q4(), expected, tools, "tool definitions");

  // A call round: reasoning and answer end in merging punctuation, the call
  // body is one data segment, the turn ends with <|im_end|> and "\n".
  ChatMessage caller = Assistant("Done.", "why.");
  caller.tool_calls.push_back(Call("c1", {{.name = "city", .value = "a}"}}));
  const std::vector<ChatMessage> round{User("Hi."), caller,
                                       ToolResult("c1", "ok.\n")};
  expected = head;
  expected.insert(
      expected.end(),
      {user_start,
       {"Hi.", false},
       effort_end,
       {"<|im_start|>assistant\n", true},
       think,
       {"why.", false},
       {"</think>", true},
       {"Done.", false},
       {"<tool_call>\n", true},
       {"<function=get_weather>\n<parameter=city>\na}\n</parameter>\n"
        "</function>\n",
        false},
       {"</tool_call>", true},
       {"<|im_end|>", true},
       {"\n", true},
       {"<|im_start|>tool\n", true},
       {"ok.\n", false},
       {"\n<|im_end|>\n", true},
       assistant_gen,
       think});
  ExpectIds(*tokenizer, round, Q4(), expected, {}, "tool call round");

  // Empty system, user and assistant text.
  const std::vector<ChatMessage> empty{
      {ChatRole::kSystem, ""}, User(""), Assistant("")};
  expected = head;
  expected.insert(expected.end(), {{"<|im_start|>system\n", true},
                                   {"<|im_end|>\n", true},
                                   user_start,
                                   effort_end,
                                   {"<|im_start|>assistant\n", true},
                                   think,
                                   {"</think>", true},
                                   {"<|im_end|>", true},
                                   {"\n", true},
                                   assistant_gen,
                                   think});
  ExpectIds(*tokenizer, empty, Q4(), expected, {}, "empty turns");
}

void TestContinuationReplay() {
  const auto tokenizer = ToyTokenizer();
  const auto continuation = [&](const ChatTemplateOptions& options) {
    return tokenizer->Decode(gufo::tokenization::EncodeAssistantContinuation(
        *tokenizer, Assistant("answer", "  why  "), options));
  };
  Expect(continuation(Q4()) == "why</think>answer",
         "Qwen4 replay: reasoning, close, answer");
  Expect(continuation(Q4("off")) == "answer",
         "thinking off prefilled the close: only the answer is replayed");
  const auto ids = gufo::tokenization::EncodeAssistantContinuation(
      *tokenizer, Assistant("answer", "  why  "), Q4());
  Expect(ids == ReferenceIds(
                    *tokenizer,
                    {{"why", false}, {"</think>", true}, {"answer", false}}),
         "replay ids equal the segment-wise encoding");
}

std::string WithCrlf(std::string value) {
  std::string out;
  for (const char c : value) {
    if (c == '\n')
      out.push_back('\r');
    out.push_back(c);
  }
  return out;
}

std::unique_ptr<gufo::core::GgufReader> Open(
    const std::vector<std::uint8_t>& binary) {
  std::string error;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &error);
  Expect(reader != nullptr, error);
  return reader;
}

void TestModelIdentity() {
  const std::string qwen4_template =
      ReadText(GUFO_QWEN4_CHAT_TEMPLATE_REFERENCE);
  std::string qwen38_template = ReadText(GUFO_QWEN38_CHAT_TEMPLATE_REFERENCE);
  Expect(!qwen4_template.empty() && !qwen38_template.empty(),
         "reference templates are readable");
  // The official Qwen3.8 template has no terminating newline.
  if (qwen38_template.ends_with('\n'))
    qwen38_template.pop_back();
  std::string error;

  const auto qwen4 = [&](std::string_view template_text) {
    return GgufBuilder()
        .Add("general.architecture", "qwen4exp")
        .Add("general.name", "Qwen4 35B A3B")
        .Add("tokenizer.ggml.pre", "qwen4")
        .Add("tokenizer.chat_template", template_text)
        .Build();
  };
  {
    const auto binary = qwen4(qwen4_template);
    const auto reader = Open(binary);
    const auto parsed = QwenChatTemplate::CreateFromGguf(*reader, &error);
    Expect(parsed != nullptr, error);
    Expect(parsed->GetProfile() == QwenChatTemplate::Profile::kQwen4Reasoning &&
               parsed->GetFamily() == ChatTemplateFamily::kQwen4 &&
               parsed->GetTemplateId() == "qwen4-chat-compiled-v1" &&
               parsed->GetTemplateSha256() ==
                   QwenChatTemplate::Qwen4TemplateSha256(),
           "the pinned Qwen4 template selects the Qwen4 formatter");
    Expect(QwenChatTemplate::ValidateGgufTemplate(*reader, &error) &&
               QwenChatTemplate::FamilyFromGguf(*reader) ==
                   ChatTemplateFamily::kQwen4,
           "validation and family agree");
  }
  {
    const auto binary = qwen4(WithCrlf(qwen4_template));
    const auto reader = Open(binary);
    const auto parsed = QwenChatTemplate::CreateFromGguf(*reader, &error);
    Expect(
        parsed != nullptr && parsed->GetTemplateSha256() ==
                                 QwenChatTemplate::Qwen4CompatTemplateSha256(),
        "the repository's CRLF copy of the template is pinned too");
  }
  {
    // The template identifies the formatter independently of the display name.
    const auto binary = GgufBuilder()
                            .Add("general.architecture", "qwen4exp")
                            .Add("general.name", "Renamed native checkpoint")
                            .Add("tokenizer.ggml.pre", "qwen35")
                            .Add("tokenizer.chat_template", qwen4_template)
                            .Build();
    const auto reader = Open(binary);
    Expect(QwenChatTemplate::CreateFromGguf(*reader, &error) != nullptr,
           "a renamed native artifact uses the pinned template");
  }
  {
    error.clear();
    const auto binary = qwen4("{{ messages }}");
    const auto reader = Open(binary);
    Expect(QwenChatTemplate::CreateFromGguf(*reader, &error) == nullptr &&
               error.find("Qwen4") != std::string::npos &&
               !QwenChatTemplate::ValidateGgufTemplate(*reader, &error),
           "an unrecognized Qwen4 template is refused, not formatted");
  }
  {
    const auto binary = qwen4(qwen38_template);
    const auto reader = Open(binary);
    Expect(QwenChatTemplate::CreateFromGguf(*reader, &error) == nullptr,
           "the Qwen3.8 template on a Qwen4 artifact is refused");
  }
  {
    const auto binary = GgufBuilder()
                            .Add("general.architecture", "qwen4exp")
                            .Add("general.name", "Qwen4 35B A3B")
                            .Add("tokenizer.ggml.pre", "qwen4")
                            .Build();
    const auto reader = Open(binary);
    Expect(QwenChatTemplate::CreateFromGguf(*reader, &error) == nullptr,
           "a Qwen4 artifact without a template is refused");
  }
  {
    const auto binary = GgufBuilder()
                            .Add("general.architecture", "qwen35")
                            .Add("general.name", "Something")
                            .Add("tokenizer.chat_template", qwen4_template)
                            .Build();
    const auto reader = Open(binary);
    Expect(QwenChatTemplate::CreateFromGguf(*reader, &error) == nullptr,
           "the Qwen4 template on another architecture is refused");
  }
  {
    // Qwen3.8-Flash-Next: the other qwen4exp artifact.
    const std::string& reference = qwen38_template;
    const auto binary = GgufBuilder()
                            .Add("general.architecture", "qwen4exp")
                            .Add("general.name", "Qwen3.8 Flash Next")
                            .Add("tokenizer.ggml.pre", "qwen35")
                            .Add("tokenizer.chat_template", reference)
                            .Build();
    const auto reader = Open(binary);
    const auto parsed = QwenChatTemplate::CreateFromGguf(*reader, &error);
    Expect(parsed != nullptr &&
               parsed->GetProfile() ==
                   QwenChatTemplate::Profile::kQwen38Reasoning &&
               QwenChatTemplate::FamilyFromGguf(*reader) ==
                   ChatTemplateFamily::kQwen38 &&
               parsed->GetTemplateId() == "qwen38-reasoning-compiled-v3",
           "Flash-Next keeps the Qwen3.8 formatter");
  }
  {
    // An unknown template on any qwen4exp artifact never falls back silently.
    const auto binary = GgufBuilder()
                            .Add("general.architecture", "qwen4exp")
                            .Add("tokenizer.chat_template", "{{ x }}")
                            .Build();
    const auto reader = Open(binary);
    Expect(QwenChatTemplate::CreateFromGguf(*reader, &error) == nullptr &&
               !QwenChatTemplate::ValidateGgufTemplate(*reader, &error),
           "an unrecognized qwen4exp template is refused");
  }
  {
    // The Unsloth UD template: the same prompts with the assistant turn
    // written as '<think>' + reasoning + '</think>' + content.
    const std::string unsloth =
        ReadText(GUFO_QWEN4_UNSLOTH_CHAT_TEMPLATE_REFERENCE);
    const auto binary = qwen4(unsloth);
    const auto reader = Open(binary);
    const auto parsed = QwenChatTemplate::CreateFromGguf(*reader, &error);
    Expect(parsed != nullptr &&
               parsed->GetTemplateSha256() ==
                   QwenChatTemplate::Qwen4UnslothTemplateSha256() &&
               parsed->GetFamily() == ChatTemplateFamily::kQwen4 &&
               parsed->GetTemplateId() == "qwen4-chat-compiled-v1",
           "the Unsloth Qwen4 template selects the Qwen4 formatter");
    Expect(QwenChatTemplate::ValidateGgufTemplate(*reader, &error),
           "the Unsloth Qwen4 template validates");
  }
  Expect(
      QwenChatTemplate::TemplateIdOf(ChatTemplateFamily::kQwen4) !=
              QwenChatTemplate::TemplateIdOf(ChatTemplateFamily::kQwen38) &&
          QwenChatTemplate::ReferenceSha256Of(ChatTemplateFamily::kQwen4) !=
              QwenChatTemplate::ReferenceSha256Of(ChatTemplateFamily::kQwen38),
      "the persistence ids differ between families");
}

}  // namespace

int main() {
  std::cout << "Running Qwen4 chat template tests...\n";
  TestRenderedGoldens();
  TestReadmeSample();
  TestSpansFrontiersAndImages();
  TestContinueFinalMessage();
  TestGenerationPromptAndOptions();
  TestQwen38OutputUnchanged();
  TestTokenLevel();
  TestContinuationReplay();
  TestModelIdentity();
  std::cout << "All Qwen4 chat template tests passed\n";
  return 0;
}
