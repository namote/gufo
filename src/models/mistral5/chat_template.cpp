#include "src/models/mistral5/chat_template.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

#include "src/core/json.hpp"
#include "src/models/mistral5/image.hpp"

namespace gufo::models::mistral5 {

namespace {

using tokenization::ChatMessage;
using tokenization::ChatRole;

// JSON as the format's Python serializer writes it: ", " and ": "
// separators, non-ASCII kept, integers as spelled, floats as Python repr.
std::string PythonJson(const json::Value& value) {
  return value.dump(json::Value::DumpOptions{
      .numbers = json::Value::Numbers::kAsParsed,
      .spaced = true,
      .floats = json::FloatStyle::kPython,
  });
}

json::Value ParseJson(std::string_view text, std::string_view what) {
  try {
    return json::parse(text);
  } catch (const std::exception& error) {
    throw std::invalid_argument(std::string(what) +
                                " is not valid JSON: " + error.what());
  }
}

// [{"type": "function", "function": {"name", "description", "parameters"}}]
// per tool, in request order.
std::string ToolsJson(std::span<const tokenization::ChatTool> tools) {
  auto list = json::Value::array();
  for (const auto& tool : tools) {
    auto function = json::Value::object();
    function["name"] = tool.name;
    function["description"] = tool.description;
    function["parameters"] = ParseJson(tool.parameters_json, "tool parameters");
    auto entry = json::Value::object();
    entry["type"] = "function";
    entry["function"] = std::move(function);
    list.push_back(std::move(entry));
  }
  return PythonJson(list);
}

std::string ArgumentsJson(const ChatMessage::ToolCall& call) {
  auto arguments = json::Value::object();
  for (const auto& argument : call.arguments)
    arguments[argument.name] = argument.is_string
                                   ? json::Value(argument.value)
                                   : ParseJson(argument.value, "tool argument");
  return PythonJson(arguments);
}

std::uint32_t Special(const tokenization::TekkenTokenizer& tokenizer,
                      std::string_view spelling) {
  const auto id = tokenizer.SpecialId(spelling);
  if (!id)
    throw std::invalid_argument("tekken vocabulary lacks the " +
                                std::string(spelling) + " token");
  return *id;
}

}  // namespace

std::string_view EffortName(ReasoningEffort effort) noexcept {
  switch (effort) {
    case ReasoningEffort::kLow:
      return "low";
    case ReasoningEffort::kHigh:
      return "high";
    case ReasoningEffort::kMax:
      return "max";
  }
  return "high";
}

ReasoningEffort ResolveReasoningEffort(const ReasoningOptions& reasoning) {
  if (reasoning.enabled == false)
    throw std::invalid_argument(
        "Mistral 5 always reasons: reasoning cannot be disabled; use "
        "reasoning_effort low");
  switch (reasoning.effort.value_or(gufo::ReasoningEffort::kHigh)) {
    case gufo::ReasoningEffort::kMinimal:
    case gufo::ReasoningEffort::kLow:
      return ReasoningEffort::kLow;
    case gufo::ReasoningEffort::kMedium:
    case gufo::ReasoningEffort::kHigh:
      return ReasoningEffort::kHigh;
    case gufo::ReasoningEffort::kXHigh:
    case gufo::ReasoningEffort::kMax:
      return ReasoningEffort::kMax;
  }
  return ReasoningEffort::kHigh;
}

ChatTemplate::ChatTemplate(const tokenization::TekkenTokenizer& tokenizer)
    : tokenizer_(tokenizer),
      ids_{
          .bos = Special(tokenizer, "<s>"),
          .eos = Special(tokenizer, "</s>"),
          .inst = Special(tokenizer, "[INST]"),
          .inst_end = Special(tokenizer, "[/INST]"),
          .tools = Special(tokenizer, "[AVAILABLE_TOOLS]"),
          .tools_end = Special(tokenizer, "[/AVAILABLE_TOOLS]"),
          .results = Special(tokenizer, "[TOOL_RESULTS]"),
          .results_end = Special(tokenizer, "[/TOOL_RESULTS]"),
          .tool_calls =
              Special(tokenizer, tokenization::NamedJsonToolSyntax::kCallOpen),
          .args = Special(tokenizer,
                          tokenization::NamedJsonToolSyntax::kArgumentsOpen),
          .system = Special(tokenizer, "[SYSTEM_PROMPT]"),
          .system_end = Special(tokenizer, "[/SYSTEM_PROMPT]"),
          .think = Special(tokenizer, "[THINK]"),
          .think_end = Special(tokenizer, "[/THINK]"),
          .settings = Special(tokenizer, "[MODEL_SETTINGS]"),
          .settings_end = Special(tokenizer, "[/MODEL_SETTINGS]"),
      } {}

void ChatTemplate::Text(std::string_view text,
                        std::vector<std::uint32_t>* ids) const {
  tokenizer_.Encode(text, ids);
}

void ChatTemplate::CheckImageTokens(const Vision& v) const {
  if (Special(tokenizer_, "[IMG]") != v.image_token ||
      Special(tokenizer_, "[IMG_BREAK]") != v.image_break_token ||
      Special(tokenizer_, "[IMG_END]") != v.image_end_token)
    throw std::invalid_argument(
        "Mistral 5: tokenizer and vision image tokens differ");
}

void ChatTemplate::Content(const ChatMessage& message,
                           const ImageRenderer* images, std::size_t* picture,
                           std::vector<std::uint32_t>* ids) const {
  const std::string_view content = message.content;
  std::size_t at = 0;
  for (const auto& part : message.images) {
    if (part.offset < at || part.offset > content.size() ||
        (part.offset < content.size() &&
         (static_cast<unsigned char>(content[part.offset]) & 0xc0) == 0x80))
      throw std::invalid_argument("Mistral 5: invalid image offset");
    // Tekken v15 places a single trailing image before the text.
    const auto offset =
        message.images.size() == 1 && part.offset == content.size()
            ? 0
            : part.offset;
    const auto prefix = content.substr(at, offset - at);
    if (picture)
      Text(std::string(prefix) + "Picture " + std::to_string(++*picture) + ": ",
           ids);
    else
      Text(prefix, ids);
    images->Append(part, *ids);
    at = offset;
  }
  Text(content.substr(at), ids);
}

void ChatTemplate::Assistant(const ChatMessage& message, bool prefix,
                             bool prefix_reasoning, Offsets* offsets,
                             std::vector<std::uint32_t>* ids) const {
  if (message.content.empty() && message.thought.empty() &&
      message.tool_calls.empty() && !prefix)
    throw std::invalid_argument(
        "an assistant message needs content, reasoning or tool calls");
  // A thought is one closed [THINK] block in place; the thought a
  // continuation resumes stays open.
  const auto thought = [&](std::string_view text, bool open) {
    ids->push_back(ids_.think);
    Text(text, ids);
    if (!open)
      ids->push_back(ids_.think_end);
  };
  // Without a saved thought the answer still follows a closed thought.
  // Otherwise the model may emit [/THINK] in the answer. Treat empty
  // thinking blocks alike, regardless of how the client split the text.
  const bool plain_answer =
      prefix && !prefix_reasoning && message.thought.empty();
  if (plain_answer)
    thought({}, false);
  if (prefix && offsets)
    offsets->continuation = ids->size();
  if (!plain_answer && message.OrderedParts()) {
    std::size_t text_at = 0;
    std::size_t thought_at = 0;
    for (std::size_t index = 0; index < message.parts.size(); ++index) {
      const auto& part = message.parts[index];
      if (part.thought) {
        thought(std::string_view(message.thought)
                    .substr(thought_at, part.end - thought_at),
                prefix_reasoning && index + 1 == message.parts.size());
        thought_at = part.end;
      } else {
        Text(std::string_view(message.content)
                 .substr(text_at, part.end - text_at),
             ids);
        text_at = part.end;
      }
    }
  } else {
    if (!message.thought.empty() || prefix_reasoning)
      thought(message.thought, prefix_reasoning);
    std::string_view content = message.content;
    // A continued plain answer drops its trailing spaces, so the model
    // writes the space-led token that follows.
    if (plain_answer)
      content = content.substr(0, content.find_last_not_of(' ') + 1);
    Text(content, ids);
  }
  for (const auto& call : message.tool_calls) {
    ids->push_back(ids_.tool_calls);
    Text(call.name, ids);
    ids->push_back(ids_.args);
    Text(ArgumentsJson(call), ids);
  }
  if (!prefix)
    ids->push_back(ids_.eos);
}

std::vector<std::uint32_t> ChatTemplate::Render(
    const server::ChatRequest& request, Offsets* offsets,
    const ImageRenderer* images) const {
  if (offsets)
    *offsets = {};
  const auto effort = ResolveReasoningEffort(request.reasoning);
  if (request.continue_final_message &&
      (request.messages.empty() ||
       request.messages.back().role != ChatRole::kAssistant))
    throw std::invalid_argument(
        "continuation requires a final assistant message");
  const auto first_user =
      std::ranges::find(request.messages, ChatRole::kUser, &ChatMessage::role);
  const std::span<const tokenization::ChatTool> tools =
      request.tool_choice == server::ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};

  std::vector<std::uint32_t> ids{ids_.bos};
  std::size_t picture = 0;
  bool instructions = true;
  auto* numbering = request.add_vision_id ? &picture : nullptr;
  for (auto message = request.messages.begin();
       message != request.messages.end(); ++message) {
    if (!message->images.empty() &&
        (!images || (message->role != ChatRole::kUser &&
                     message->role != ChatRole::kTool)))
      throw std::invalid_argument(
          "Mistral 5: image input requires a vision encoder and a user or tool "
          "message");
    switch (message->role) {
      case ChatRole::kSystem:
      case ChatRole::kDeveloper:
        ids.push_back(ids_.system);
        Text(message->content, &ids);
        Text(message->framing_suffix, &ids);
        ids.push_back(ids_.system_end);
        break;
      case ChatRole::kUser:
        // Tools and settings precede the first user turn only.
        if (message == first_user) {
          if (!tools.empty()) {
            ids.push_back(ids_.tools);
            Text(ToolsJson(tools), &ids);
            ids.push_back(ids_.tools_end);
          }
          // System instructions and tools have a stable token boundary.
          // A change of effort or user content may reuse that entire prefix.
          if (offsets && instructions && ids.size() > 1)
            offsets->system = ids.size();
          auto settings = json::Value::object();
          settings["reasoning_effort"] = std::string(EffortName(effort));
          ids.push_back(ids_.settings);
          Text(PythonJson(settings), &ids);
          ids.push_back(ids_.settings_end);
        }
        ids.push_back(ids_.inst);
        Content(*message, images, numbering, &ids);
        ids.push_back(ids_.inst_end);
        break;
      case ChatRole::kAssistant: {
        const bool prefix = request.continue_final_message &&
                            message + 1 == request.messages.end();
        instructions = false;
        Assistant(*message, prefix, prefix && request.continue_final_reasoning,
                  offsets, &ids);
        break;
      }
      case ChatRole::kTool:
        instructions = false;
        ids.push_back(ids_.results);
        Content(*message, images, numbering, &ids);
        ids.push_back(ids_.results_end);
        break;
    }
  }
  return ids;
}

std::array<ChatTemplate::Marker, 4> ChatTemplate::Markers() const {
  return {{{ids_.think, "<think>"},
           {ids_.think_end, "</think>"},
           {ids_.tool_calls, tokenization::NamedJsonToolSyntax::kCallOpen},
           {ids_.args, tokenization::NamedJsonToolSyntax::kArgumentsOpen}}};
}

void ChatTemplate::DecodeGenerated(std::span<const std::uint32_t> ids,
                                   std::string* text) const {
  const auto markers = Markers();
  std::size_t run = 0;
  const auto flush = [&](std::size_t end) {
    if (end > run)
      tokenizer_.Decode(
          ids.subspan(run, end - run), text,
          tokenization::TekkenTokenizer::SpecialRender::kOmitControl);
  };
  for (std::size_t index = 0; index < ids.size(); ++index) {
    const auto marker = std::ranges::find(markers, ids[index], &Marker::id);
    if (marker == markers.end())
      continue;
    flush(index);
    text->append(marker->spelling);
    run = index + 1;
  }
  flush(ids.size());
}

void ChatTemplate::EncodeGenerated(std::string_view text,
                                   std::vector<std::uint32_t>* ids) const {
  const auto markers = Markers();
  std::size_t run = 0;
  for (std::size_t at = 0; at < text.size();) {
    const auto marker =
        std::ranges::find_if(markers, [&](const Marker& candidate) {
          return text.substr(at).starts_with(candidate.spelling);
        });
    if (marker == markers.end()) {
      ++at;
      continue;
    }
    if (at > run)
      Text(text.substr(run, at - run), ids);
    ids->push_back(marker->id);
    at += marker->spelling.size();
    run = at;
  }
  if (text.size() > run)
    Text(text.substr(run), ids);
}

std::size_t ChatTemplate::CountReasoningTokens(
    std::span<const std::uint32_t> ids, server::OutputPhase initial) const {
  if (initial == server::OutputPhase::kContent || ids.empty() ||
      (initial == server::OutputPhase::kAuto && ids.front() != ids_.think))
    return 0;
  const auto end = std::ranges::find_if(ids, [&](auto id) {
    return id == ids_.think_end || id == ids_.tool_calls;
  });
  return static_cast<std::size_t>(end - ids.begin());
}

}  // namespace gufo::models::mistral5
