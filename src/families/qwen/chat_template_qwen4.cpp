// Qwen4 prompt formatter. encoding_qwen4.py (Qwen/Qwen4-35B-A3B) is the
// ground truth; every literal below is copied from it. Where its Jinja
// compatibility template disagrees, this file follows the encoder:
//  - tool results are reordered by tool_call_id for media-free runs only (the
//    encoder also reorders runs with media, but a media prompt pairs its
//    images with messages in input order, so those runs keep it, as the Jinja
//    does);
//  - assistant and reasoning text are trimmed as Python's str.strip trims.

#include "src/families/qwen/chat_template_qwen4.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/control_tokens.hpp"

namespace gufo::tokenization::detail {
namespace {

// One rendering. Data (message text, reasoning, tool schemas and arguments) is
// appended through Data() so it is tokenized as ordinary text; everything else
// is framing that may spell control tokens.
class Writer {
public:
  Writer(std::vector<ContentSpan>* spans,
         std::vector<std::size_t>* image_offsets)
      : spans_(spans), image_offsets_(image_offsets) {}

  void Frame(std::string_view text) { output_.append(text); }

  // A segment boundary of the reference encoder inside framing text: the
  // text on either side is tokenized separately even where no data lies
  // between (a zero-length isolated span).
  void Split() {
    if (spans_ != nullptr)
      spans_->push_back({output_.size(), 0, true});
  }

  void Data(std::string_view text) {
    if (text.empty())
      return;
    if (spans_ != nullptr)
      spans_->push_back({output_.size(), text.size(), true});
    output_.append(text);
  }

  // A message's content: text parts as data, each image as the vision
  // placeholder run (control tokens) at its recorded offset.
  void Content(const ChatMessage& message, bool trim) {
    if (message.images.empty()) {
      Data(trim ? TrimReasoning(message.content)
                : std::string_view(message.content));
      return;
    }
    std::size_t cursor = 0;
    for (const auto& image : message.images) {
      Data(std::string_view(message.content)
               .substr(cursor, image.offset - cursor));
      output_.append(kVisionStart);
      if (image_offsets_ != nullptr)
        image_offsets_->push_back(output_.size());
      output_.append(kImagePad).append(kVisionEnd);
      cursor = image.offset;
    }
    Data(std::string_view(message.content).substr(cursor));
  }

  std::string& output() { return output_; }

private:
  std::string output_;
  std::vector<ContentSpan>* spans_;
  std::vector<std::size_t>* image_offsets_;
};

std::string_view EffortName(const ChatTemplateOptions& options) {
  if (!options.enable_thinking)
    return "off";
  switch (options.reasoning_effort) {
    case QwenReasoningEffort::kLow:
      return "low";
    case QwenReasoningEffort::kXHigh:
      return "xhigh";
    case QwenReasoningEffort::kMedium:
    case QwenReasoningEffort::kHigh:
      return "high";
  }
  return "high";
}

// json.dumps(..., ensure_ascii=False) of one string.
void AppendJsonString(std::string& output, std::string_view value) {
  constexpr char kHex[] = "0123456789abcdef";
  output.push_back('"');
  for (const unsigned char character : value) {
    switch (character) {
      case '"':
        output.append("\\\"");
        break;
      case '\\':
        output.append("\\\\");
        break;
      case '\b':
        output.append("\\b");
        break;
      case '\f':
        output.append("\\f");
        break;
      case '\n':
        output.append("\\n");
        break;
      case '\r':
        output.append("\\r");
        break;
      case '\t':
        output.append("\\t");
        break;
      default:
        if (character < 0x20) {
          output.append("\\u00");
          output.push_back(kHex[character >> 4]);
          output.push_back(kHex[character & 0xf]);
        } else {
          output.push_back(static_cast<char>(character));
        }
        break;
    }
  }
  output.push_back('"');
}

// json.dumps separators: ", " and ": " outside strings. Already spaced JSON
// (the server's tojson of replayed history) is left as it is.
std::string PythonSpacing(std::string_view value) {
  std::string output;
  output.reserve(value.size() + value.size() / 8);
  bool in_string = false;
  bool escaped = false;
  for (std::size_t index = 0; index < value.size(); ++index) {
    const char character = value[index];
    output.push_back(character);
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (character == '\\') {
        escaped = true;
      } else if (character == '"') {
        in_string = false;
      }
      continue;
    }
    if (character == '"') {
      in_string = true;
    } else if ((character == ':' || character == ',') &&
               (index + 1 == value.size() || value[index + 1] != ' ')) {
      output.push_back(' ');
    }
  }
  return output;
}

std::string ToolSchema(const ChatTool& tool) {
  if (!tool.definition_json.empty())
    return PythonSpacing(tool.definition_json);
  std::string schema = "{\"type\": \"function\", \"function\": {\"name\": ";
  AppendJsonString(schema, tool.name);
  if (!tool.description.empty()) {
    schema.append(", \"description\": ");
    AppendJsonString(schema, tool.description);
  }
  schema.append(", \"parameters\": ");
  schema.append(tool.parameters_json.empty()
                    ? "{}"
                    : PythonSpacing(tool.parameters_json));
  schema.append("}}");
  return schema;
}

// _render_tools_block
void AppendTools(Writer& writer, std::span<const ChatTool> tools) {
  writer.Frame(
      "# Tools\n\n"
      "You may call one or more functions to assist with the user query.\n\n"
      "You are provided with function signatures within <tools></tools> XML "
      "tags:\n<tools>\n");
  for (const auto& tool : tools) {
    writer.Data(ToolSchema(tool));
    writer.Frame("\n");
  }
  writer.Split();
  writer.Frame(
      "</tools>\n\nIf you choose to call a function, use exactly this "
      "format:\n");
  writer.Frame(kToolCallStart);
  writer.Frame("\n");
  writer.Data(
      "<function={function-name}>\n"
      "<parameter={parameter-name}>\n"
      "{parameter-value}\n"
      "</parameter>\n"
      "</function>\n");
  writer.Frame(TaggedToolSyntax::kCallClose);
}

// _tool_call_segments: the control tokens frame one data body.
void AppendToolCall(Writer& writer, const ChatMessage::ToolCall& call) {
  writer.Frame(kToolCallStart);
  writer.Frame("\n");
  std::string body = "<function=";
  body.append(call.name).append(">\n");
  for (const auto& argument : call.arguments) {
    body.append("<parameter=").append(argument.name).append(">\n");
    // Typed values are json.dumps text; the server stores them compact.
    body.append(argument.is_string ? argument.value
                                   : PythonSpacing(argument.value))
        .append("\n</parameter>\n");
  }
  body.append("</function>\n");
  writer.Data(body);
  writer.Frame(TaggedToolSyntax::kCallClose);
}

// _reorder_tool_results: each run of tool messages follows the call order of
// the assistant before it when every message names one of its calls by id.
std::vector<std::size_t> RenderOrder(std::span<const ChatMessage> messages) {
  std::vector<std::size_t> order;
  order.reserve(messages.size());
  std::vector<std::string_view> call_ids;
  for (std::size_t index = 0; index < messages.size();) {
    const auto& message = messages[index];
    if (message.role == ChatRole::kAssistant) {
      call_ids.clear();
      for (const auto& call : message.tool_calls) {
        // Position counts every call; id-less ones are skipped and the first
        // of duplicate ids wins.
        call_ids.push_back(!call.id.empty() &&
                                   std::find(call_ids.begin(), call_ids.end(),
                                             call.id) == call_ids.end()
                               ? std::string_view(call.id)
                               : std::string_view());
      }
    }
    if (message.role != ChatRole::kTool) {
      order.push_back(index++);
      continue;
    }
    std::vector<std::pair<std::size_t, std::size_t>> run;  // position, index
    bool resolved = true;
    for (; index < messages.size() && messages[index].role == ChatRole::kTool;
         ++index) {
      const auto& result = messages[index];
      const auto found = result.tool_call_id.empty()
                             ? call_ids.end()
                             : std::find(call_ids.begin(), call_ids.end(),
                                         std::string_view(result.tool_call_id));
      if (found == call_ids.end() || !result.images.empty())
        resolved = false;
      run.emplace_back(static_cast<std::size_t>(found - call_ids.begin()),
                       index);
    }
    if (resolved)
      std::stable_sort(
          run.begin(), run.end(),
          [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& entry : run)
      order.push_back(entry.second);
  }
  return order;
}

}  // namespace

std::optional<std::string> RenderQwen4(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options, std::string* error_msg,
    std::vector<std::size_t>* image_offsets, std::size_t* stable_prefix_bytes,
    std::vector<ContentSpan>* content_spans, std::size_t* system_prefix_bytes) {
  const auto fail = [&](std::string message) -> std::optional<std::string> {
    if (error_msg != nullptr)
      *error_msg = std::move(message);
    return std::nullopt;
  };
  if (messages.empty())
    return fail("No messages provided");
  if (options.continue_final_message &&
      (options.add_generation_prompt ||
       messages.back().role != ChatRole::kAssistant ||
       !messages.back().tool_calls.empty()))
    return fail(
        "continuation requires a final assistant text message and "
        "no generation prompt");

  std::size_t estimated_len = 160;
  for (const auto& message : messages) {
    estimated_len += message.content.size() + message.framing_suffix.size() +
                     message.thought.size() + 48 + message.images.size() * 64;
    std::size_t previous = 0;
    for (const auto& image : message.images) {
      if ((message.role != ChatRole::kUser &&
           message.role != ChatRole::kTool) ||
          image.bytes == nullptr || image.offset < previous ||
          image.offset > message.content.size())
        return fail("invalid user or tool image content");
      previous = image.offset;
    }
    for (const auto& call : message.tool_calls) {
      estimated_len += call.name.size() + 64;
      for (const auto& argument : call.arguments)
        estimated_len += argument.name.size() + argument.value.size() + 40;
    }
  }
  for (const auto& tool : tools)
    estimated_len += tool.name.size() + tool.description.size() +
                     tool.parameters_json.size() +
                     2 * tool.definition_json.size() + 512;
  if (estimated_len > options.max_output_bytes ||
      estimated_len >
          static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    return fail("Rendered prompt estimated length (" +
                std::to_string(estimated_len) +
                " bytes) exceeds maximum bound (" +
                std::to_string(options.max_output_bytes) + " bytes)");

  const auto order = RenderOrder(messages);
  const auto at = [&](std::size_t position) -> const ChatMessage& {
    return messages[order[position]];
  };
  const auto is_system = [](const ChatMessage& message) {
    return message.role == ChatRole::kSystem ||
           message.role == ChatRole::kDeveloper;
  };

  // With preserve_thinking off, reasoning survives only on and after the last
  // user turn; with no user turn it all survives.
  std::ptrdiff_t last_user = -1;
  for (std::size_t position = order.size(); position > 0; --position)
    if (at(position - 1).role == ChatRole::kUser) {
      last_user = static_cast<std::ptrdiff_t>(position - 1);
      break;
    }

  Writer writer(content_spans, image_offsets);
  auto& output = writer.output();
  output.reserve(estimated_len);

  // The effort turn always opens the prompt; tools join it.
  writer.Frame(kImStart);
  writer.Frame("system\n");
  std::string effort = "Reasoning effort is set to ";
  effort.append(EffortName(options)).append(".");
  writer.Data(effort);
  if (!tools.empty()) {
    writer.Frame("\n\n");
    writer.Split();
    AppendTools(writer, tools);
  }
  writer.Frame(kImEnd);
  writer.Frame("\n");

  // A shared frontier: the end of the leading system turns, which the next
  // turn's control token starts after.
  std::size_t leading_system = 0;
  while (leading_system < order.size() && is_system(at(leading_system)))
    ++leading_system;
  std::size_t system_end = 0;

  // Agent clients may end every request with a user message that the next
  // request replaces (per-turn runtime context); keep the checkpoint before
  // it, as the Qwen3.8 formatter does.
  const bool final_user_turn =
      last_user >= 0 &&
      static_cast<std::size_t>(last_user) + 1 == order.size() &&
      at(order.size() - 1).images.empty() && order.size() >= 2 &&
      (at(order.size() - 2).role == ChatRole::kTool ||
       at(order.size() - 2).role == ChatRole::kUser);
  bool seen_assistant = false;
  std::optional<std::size_t> final_user_start;
  std::optional<std::size_t> mutable_reasoning;

  for (std::size_t position = 0; position < order.size(); ++position) {
    const auto& message = at(position);
    if (position == leading_system)
      system_end = output.size();
    switch (message.role) {
      case ChatRole::kSystem:
      case ChatRole::kDeveloper:
        writer.Frame(kImStart);
        writer.Frame("system\n");
        writer.Content(message, false);
        // Server-authored instructions are framing, not client data.
        writer.Frame(message.framing_suffix);
        writer.Frame(kImEnd);
        writer.Frame("\n");
        break;
      case ChatRole::kUser:
        if (final_user_turn && seen_assistant &&
            static_cast<std::ptrdiff_t>(position) == last_user)
          final_user_start = output.size();
        writer.Frame(kImStart);
        writer.Frame("user\n");
        writer.Content(message, false);
        writer.Frame(kImEnd);
        writer.Frame("\n");
        break;
      case ChatRole::kTool:
        writer.Frame(kImStart);
        writer.Frame("tool\n");
        writer.Split();
        writer.Content(message, false);
        writer.Frame("\n");
        writer.Frame(kImEnd);
        writer.Frame("\n");
        break;
      case ChatRole::kAssistant: {
        seen_assistant = true;
        const bool continuing =
            options.continue_final_message && position + 1 == order.size();
        const bool open_reasoning =
            continuing && options.continue_final_reasoning;
        const bool dropped = !options.preserve_thinking &&
                             static_cast<std::ptrdiff_t>(position) < last_user;
        // A new user turn will drop the reasoning of assistants after the
        // last one: the stable conversation ends before the first of them.
        if (!options.preserve_thinking &&
            static_cast<std::ptrdiff_t>(position) > last_user &&
            !mutable_reasoning)
          mutable_reasoning = output.size();
        writer.Frame(kImStart);
        writer.Frame("assistant\n");
        writer.Frame(kThinkStart);
        if (!dropped)
          writer.Data(open_reasoning ? std::string_view(message.thought)
                                     : TrimReasoning(message.thought));
        if (!open_reasoning)
          writer.Frame(kThinkEnd);
        // A finished turn trims its text; an unfinished one keeps the
        // whitespace that may become interior when the reply resumes.
        if (continuing)
          writer.Data(message.content);
        else
          writer.Content(message, true);
        for (const auto& call : message.tool_calls)
          AppendToolCall(writer, call);
        if (!continuing) {
          writer.Frame(kImEnd);
          writer.Frame("\n");
        }
        break;
      }
    }
    if (output.size() > options.max_output_bytes)
      return fail("Prompt exceeded max output bytes during message rendering");
  }

  if (stable_prefix_bytes != nullptr)
    *stable_prefix_bytes = std::min(mutable_reasoning.value_or(output.size()),
                                    final_user_start.value_or(output.size()));
  if (options.add_generation_prompt)
    writer.Frame(GenerationPrompt(options));
  if (output.size() > options.max_output_bytes)
    return fail("Prompt exceeded max output bytes after generation prompt");
  if (system_prefix_bytes != nullptr)
    *system_prefix_bytes = system_end;
  return std::move(output);
}

std::string Qwen4AssistantContinuationText(const ChatMessage& message,
                                           const ChatTemplateOptions& options,
                                           std::vector<ContentSpan>* spans) {
  Writer writer(spans, nullptr);
  if (options.continue_final_reasoning) {
    writer.Data(message.thought);
  } else {
    // Thinking off prefilled `</think>` in the generation prompt.
    if (options.enable_thinking) {
      writer.Data(TrimReasoning(message.thought));
      writer.Frame(kThinkEnd);
    }
    writer.Data(message.content);
  }
  return std::move(writer.output());
}

}  // namespace gufo::tokenization::detail
