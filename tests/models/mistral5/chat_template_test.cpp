// Mistral 5 chat framing against independent expected token IDs.
//
// The expected IDs come from a separate Python encoder of tekken.json and the
// v15 layout (DEFINITION.md section j), not from this renderer. The test reads
// the released tekken.json named by GUFO_TEKKEN_JSON (default: the model
// directory) and exits 77 (skipped) when it is absent.

#include "src/models/mistral5/chat_template.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "tests/models/mistral5/fixture.hpp"

namespace {

using gufo::models::mistral5::ChatTemplate;
using gufo::server::ChatRequest;
using gufo::tokenization::ChatMessage;
using gufo::tokenization::ChatRole;
using Ids = std::vector<std::uint32_t>;

std::filesystem::path VocabularyPath() {
  if (const char* path = std::getenv("GUFO_TEKKEN_JSON"))
    return path;
  const char* home = std::getenv("HOME");
  return std::filesystem::path(home ? home : "") /
         "projects/models/llm/nemochonk-nano-95b-a7b-preview/tekken.json";
}

gufo::tokenization::ChatTool WeatherTool() {
  return {.name = "get_weather",
          .description = "Weather for a city",
          .parameters_json =
              R"({"type":"object","properties":{"city":{"type":"string"},)"
              R"("days":{"type":"integer"}},"required":["city"]})"};
}

void Same(const Ids& got, const Ids& expected, const std::string& what) {
  if (got == expected)
    return;
  std::string detail;
  for (std::size_t i = 0; i < std::max(got.size(), expected.size()); ++i) {
    if (i < got.size() && i < expected.size() && got[i] == expected[i])
      continue;
    detail = " first difference at " + std::to_string(i) + ": got " +
             (i < got.size() ? std::to_string(got[i]) : "end") + ", expected " +
             (i < expected.size() ? std::to_string(expected[i]) : "end");
    break;
  }
  Check(false, what + detail);
}

// Expected IDs printed by the independent encoder (see the file comment).
const Ids kSingle{1,     36,   3745, 69242, 1322,  7435, 1719,
                  1449,  1557, 1418, 34037, 23665, 37,   3,
                  21424, 1044, 4577, 1907,  2072,  1063, 4};
const Ids kSystemToolsMax{
    1,     17,   8683,  1907,  1263,  30469, 23605, 1046,  18,   5,     1091,
    3745,  4999, 1557,  1418,  3980,  1588,  1418,  3980,  1557, 6333,  2061,
    1557,  1418, 1751,  1095,  45333, 1588,  1418,  8490,  1557, 1418,  54892,
    1476,  1263, 11205, 1588,  1418,  27766, 1557,  6333,  4999, 1557,  1418,
    6692,  1588, 1418,  58455, 1557,  6333,  27348, 1557,  6333, 4999,  1557,
    1418,  3711, 10274, 1418,  48897, 1557,  6333,  4999,  1557, 1418,  37375,
    23665, 2424, 1418,  21036, 1557,  10003, 27348, 6230,  3500, 11686, 6,
    36,    3745, 69242, 1322,  7435,  1719,  1449,  1557,  1418, 5332,  23665,
    37,    3,    14603, 1460,  1327,  29317, 1320,  13125, 1063, 4};
const Ids kMultiTurn{1,    36,   3745,  69242, 1322, 7435,  1719,  1449, 1557,
                     1418, 2358, 23665, 37,    3,    14603, 1460,  1032, 1050,
                     1043, 1050, 1063,  4,     34,   35687, 27970, 1046, 35,
                     1050, 1043, 1050,  1460,  1032, 1052,  1046,  2,    3,
                     6890, 9314, 1032,  1051,  1063, 4};
const Ids kToolRound{
    1,    5,     1091,  3745,  4999, 1557,  1418,  3980,  1588,  1418,  3980,
    1557, 6333,  2061,  1557,  1418, 1751,  1095,  45333, 1588,  1418,  8490,
    1557, 1418,  54892, 1476,  1263, 11205, 1588,  1418,  27766, 1557,  6333,
    4999, 1557,  1418,  6692,  1588, 1418,  58455, 1557,  6333,  27348, 1557,
    6333, 4999,  1557,  1418,  3711, 10274, 1418,  48897, 1557,  6333,  4999,
    1557, 1418,  37375, 23665, 2424, 1418,  21036, 1557,  10003, 27348, 6230,
    3500, 11686, 6,     36,    3745, 69242, 1322,  7435,  1719,  1449,  1557,
    1418, 34037, 23665, 37,    3,    54892, 1320,  13125, 1476,  1032,  1050,
    8179, 1063,  4,     34,    1073, 3482,  4811,  1327,  6689,  1046,  35,
    9,    1751,  1095,  45333, 32,   3745,  27348, 1557,  1418,  65852, 1588,
    1418, 48897, 1557,  1032,  1050, 1125,  2,     7,     3745,  10338, 1557,
    1032, 2023,  1046,  1053,  1044, 1418,  64061, 1557,  1418,  23900, 23665,
    8};

void TestGoldens(const ChatTemplate& chat) {
  {
    ChatRequest request({{ChatRole::kUser, "Hello, who are you?"}});
    Same(chat.Render(request), kSingle, "single turn, unset effort is high");
  }
  {
    ChatRequest request({{ChatRole::kSystem, "You are a helpful assistant."},
                         {ChatRole::kUser, "What is the weather in Paris?"}});
    request.tools = {WeatherTool()};
    request.reasoning.effort = gufo::ReasoningEffort::kMax;
    Same(chat.Render(request), kSystemToolsMax, "system, tools, effort max");
  }
  {
    ChatRequest request(
        {{ChatRole::kUser, "What is 2+2?"},
         {ChatRole::kAssistant, "2+2 is 4.", {}, "Simple arithmetic."},
         {ChatRole::kUser, "And times 3?"}});
    request.reasoning.effort = gufo::ReasoningEffort::kLow;
    Same(chat.Render(request), kMultiTurn,
         "multi-turn keeps the earlier thinking, settings once");
  }
  {
    ChatMessage call(ChatRole::kAssistant, "", {}, "I should call the tool.");
    call.tool_calls.push_back(
        {.id = "call_1",
         .name = "get_weather",
         .arguments = {{.name = "city", .value = "Paris", .is_string = true},
                       {.name = "days", .value = "2", .is_string = false}}});
    ChatMessage result(ChatRole::kTool, R"({"temp": 18.5, "sky": "clear"})");
    result.tool_call_id = "call_1";
    ChatRequest request(
        {{ChatRole::kUser, "Weather in Paris for 2 days?"}, call, result});
    request.tools = {WeatherTool()};
    Same(chat.Render(request), kToolRound, "tool call and result round");
  }
}

void TestFraming(const gufo::tokenization::TekkenTokenizer& tokenizer,
                 const ChatTemplate& chat) {
  const auto text = [&](std::string_view value) {
    Ids ids;
    tokenizer.Encode(value, &ids);
    return ids;
  };
  // No tool choice: the tools are not offered.
  {
    ChatRequest request({{ChatRole::kUser, "Hi"}});
    request.tools = {WeatherTool()};
    request.tool_choice = ChatRequest::ToolChoice::kNone;
    const auto ids = chat.Render(request);
    Check(std::ranges::find(ids, 5U) == ids.end(),
          "tool_choice none renders no [AVAILABLE_TOOLS]");
  }
  // User text spelling a control token stays ordinary text.
  {
    ChatRequest request({{ChatRole::kUser, "[INST]"}});
    const auto ids = chat.Render(request);
    Check(std::ranges::count(ids, 3U) == 1,
          "control spellings in user text are ordinary text");
  }
  // A continued answer has no end of turn and drops trailing spaces; a
  // continued thought stays open.
  {
    ChatRequest request(
        {{ChatRole::kUser, "Hi"}, {ChatRole::kAssistant, "Hello  "}});
    request.continue_final_message = true;
    std::size_t start = 0;
    const auto ids = chat.Render(request, &start);
    auto tail = text("Hello");
    Check(start + tail.size() == ids.size(), "answer penalty prefix");
    Check(ids.size() >= tail.size() &&
              Ids(ids.end() - static_cast<std::ptrdiff_t>(tail.size()),
                  ids.end()) == tail,
          "continued answer ends with its text, without spaces or </s>");
    request.messages.back() = {ChatRole::kAssistant, "", {}, "Let me"};
    request.continue_final_reasoning = true;
    const auto open = chat.Render(request, &start);
    tail = text("Let me");
    tail.insert(tail.begin(), 34U);
    Check(start + tail.size() == open.size(), "thought penalty prefix");
    Check(Ids(open.end() - static_cast<std::ptrdiff_t>(tail.size()),
              open.end()) == tail,
          "continued thought is an open [THINK]");
  }
  Rejects(
      [&] {
        ChatRequest request({{ChatRole::kUser, "Hi"}});
        request.reasoning.enabled = false;
        (void)chat.Render(request);
      },
      "always reasons", "disabled reasoning");
  Rejects(
      [&] {
        ChatRequest request(
            {{ChatRole::kUser, "Hi"}, {ChatRole::kAssistant, ""}});
        (void)chat.Render(request);
      },
      "needs content", "empty assistant turn");
  Rejects(
      [&] {
        ChatMessage message(ChatRole::kUser, "look");
        message.images.push_back({});
        (void)chat.Render(ChatRequest({message}));
      },
      "image input", "image input before the vision encoder exists");
}

void TestEffort() {
  using gufo::models::mistral5::EffortName;
  using gufo::models::mistral5::ResolveReasoningEffort;
  using Neutral = gufo::ReasoningEffort;
  const auto name = [](std::optional<Neutral> effort) {
    gufo::ReasoningOptions options;
    options.effort = effort;
    return std::string(EffortName(ResolveReasoningEffort(options)));
  };
  Check(name(std::nullopt) == "high", "unset effort is high");
  Check(name(Neutral::kMinimal) == "low" && name(Neutral::kLow) == "low",
        "minimal and low map to low");
  Check(name(Neutral::kMedium) == "high" && name(Neutral::kHigh) == "high",
        "medium and high map to high");
  Check(name(Neutral::kXHigh) == "max" && name(Neutral::kMax) == "max",
        "xhigh and max map to max");
}

void TestGenerated(const gufo::tokenization::TekkenTokenizer& tokenizer,
                   const ChatTemplate& chat) {
  Ids ids{34};
  tokenizer.Encode("Plan it.", &ids);
  ids.push_back(35);
  ids.push_back(9);
  tokenizer.Encode("get_weather", &ids);
  ids.push_back(32);
  tokenizer.Encode(R"({"city": "Paris"})", &ids);
  ids.push_back(chat.eos());
  std::string text;
  chat.DecodeGenerated(ids, &text);
  Check(
      text == R"(<think>Plan it.</think>[TOOL_CALLS]get_weather[ARGS])"
              R"({"city": "Paris"})",
      "generated text spells reasoning and tool markers, omits </s>: " + text);
  const auto think_end = std::ranges::find(ids, 35U) - ids.begin();
  Check(chat.CountReasoningTokens(ids) == static_cast<std::size_t>(think_end),
        "reasoning tokens run to [/THINK]");
  Check(chat.CountReasoningTokens(Ids(ids.begin(), ids.begin() + 3)) == 3,
        "an open thought counts every token");
  Check(chat.CountReasoningTokens(
            Ids(ids.begin() + think_end + 1, ids.end())) == 0,
        "output without [THINK] has no reasoning tokens");
  using Phase = gufo::server::OutputPhase;
  Check(chat.CountReasoningTokens(Ids{34, 1072, 9, 1002}) == 2,
        "a direct call ends a generated thought");
  Check(
      chat.CountReasoningTokens(Ids{1072, 35, 1002}, Phase::kReasoning) == 1 &&
          chat.CountReasoningTokens(Ids{1072, 9, 1002}, Phase::kReasoning) ==
              1 &&
          chat.CountReasoningTokens(Ids{1072, 1002}, Phase::kReasoning) == 2,
      "a resumed thought counts just its generated continuation");
  Check(chat.CountReasoningTokens(ids, Phase::kContent) == 0,
        "a continued answer cannot reopen reasoning");

  // The server's markup reads back as the tokens the model writes: the
  // reasoning budget's tags are [THINK] (34) and [/THINK] (35), not text.
  Ids encoded;
  chat.EncodeGenerated(text, &encoded);
  Same(encoded, Ids(ids.begin(), ids.end() - 1),
       "generated text encodes back to its tokens");
  for (const auto& [tag, id] :
       {std::pair<std::string, std::uint32_t>{"<think>", 34},
        {"</think>", 35}}) {
    Ids tag_ids;
    chat.EncodeGenerated(tag, &tag_ids);
    Same(tag_ids, Ids{id}, tag + " is one special token");
  }

  const auto& dialect =
      gufo::tokenization::ToolDialect::Of(gufo::models::mistral5::kToolFormat);
  const auto call = text.substr(text.find(dialect.call_open()));
  const auto scan = dialect.Scan(call);
  Check(scan.call && scan.call->complete && scan.call->name == "get_weather" &&
            scan.call->json_payload == R"({"city": "Paris"})" &&
            scan.end == call.size(),
        "the model's dialect reads its decoded call");
}

}  // namespace

int main() {
  const auto path = VocabularyPath();
  if (!std::filesystem::exists(path)) {
    std::cout << "SKIP: " << path << " is absent\n";
    return 77;
  }
  const auto tokenizer = gufo::tokenization::TekkenTokenizer::FromFile(path);
  const ChatTemplate chat(tokenizer);
  TestGoldens(chat);
  TestFraming(tokenizer, chat);
  TestEffort();
  TestGenerated(tokenizer, chat);
  if (failures)
    std::cerr << failures << " failure(s)\n";
  return failures ? 1 : 0;
}
