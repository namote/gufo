// Mistral 5 chat framing against independent expected token IDs.
//
// The expected IDs come from a separate Python encoder of tekken.json and the
// v15 layout (DEFINITION.md section j), not from this renderer. The test reads
// the released tekken.json named by GUFO_TEKKEN_JSON (default: the model
// directory) and exits 77 (skipped) when it is absent.

#include "src/models/mistral5/chat_template.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/core/media/image_generation.hpp"
#include "src/core/media/image_resize.hpp"
#include "src/models/mistral5/image.hpp"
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
    ChatTemplate::Offsets offsets;
    const auto ids = chat.Render(request, &offsets);
    Same(ids, kSystemToolsMax, "system, tools, effort max");
    Check(offsets.system == 77 && ids.at(offsets.system) == 36,
          "shared checkpoint precedes the variable effort");
    request.reasoning.effort = gufo::ReasoningEffort::kLow;
    request.messages.back().content = "A different question.";
    const auto other = chat.Render(request);
    Check(std::equal(ids.begin(), ids.begin() + offsets.system, other.begin()),
          "shared tools and system prefix survives a new question");
    request.tools.clear();
    (void)chat.Render(request, &offsets);
    Check(offsets.system == 9, "leading system message alone");
    request.messages.erase(request.messages.begin());
    (void)chat.Render(request, &offsets);
    Check(offsets.system == 0, "no instructions to checkpoint");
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
    ChatTemplate::Offsets offsets;
    const auto ids = chat.Render(request, &offsets);
    auto tail = text("Hello");
    Check(offsets.continuation + tail.size() == ids.size(),
          "answer penalty prefix");
    Check(offsets.continuation >= 2 && ids[offsets.continuation - 2] == 34U &&
              ids[offsets.continuation - 1] == 35U,
          "answer without a saved thought follows a closed thought");
    Check(ids.size() >= tail.size() &&
              Ids(ids.end() - static_cast<std::ptrdiff_t>(tail.size()),
                  ids.end()) == tail,
          "continued answer ends with its text, without spaces or </s>");
    request.messages.back() = {ChatRole::kAssistant, ""};
    const auto empty = chat.Render(request, &offsets);
    Check(empty.size() == offsets.continuation && empty.size() >= 2 &&
              empty[empty.size() - 2] == 34U && empty.back() == 35U,
          "continue at the answer boundary without penalizing its framing");
    auto& reply = request.messages.back();
    reply.AppendThoughtPart("");
    reply.AppendTextPart("Hel");
    reply.AppendTextPart("lo  ");
    const auto parts = chat.Render(request, &offsets);
    Check(parts == ids && offsets.continuation + tail.size() == parts.size(),
          "empty thought and split text resume like one plain answer");
    reply = {ChatRole::kAssistant, "Hello", {}, "A thought"};
    const auto saved = chat.Render(request, &offsets);
    Check(std::ranges::count(saved, 34U) == 1 &&
              std::ranges::count(saved, 35U) == 1 &&
              saved.at(offsets.continuation) == 34U,
          "a supplied thought counts toward the replayed prefix");
    request.messages.back() = {ChatRole::kAssistant, "", {}, "Let me"};
    request.continue_final_reasoning = true;
    const auto open = chat.Render(request, &offsets);
    tail = text("Let me");
    tail.insert(tail.begin(), 34U);
    Check(offsets.continuation + tail.size() == open.size(),
          "thought penalty prefix");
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
      "image input", "image input with no vision encoder");
}

void TestImages(const ChatTemplate& chat) {
  namespace m5 = gufo::models::mistral5;
  const auto v = *m5::Config::Parse(Fixture()).vision;
  chat.CheckImageTokens(v);
  const auto png = [](std::uint8_t red) {
    gufo::media::image::Image img{29, 55, {}};
    for (int i = 0; i < img.width * img.height; ++i)
      img.rgba.insert(img.rgba.end(), {red, 0, 128, 255});
    return std::make_shared<const std::vector<std::uint8_t>>(
        gufo::media::image::EncodePng(img));
  };
  const auto a = png(200), b = png(20);
  ChatMessage msg(ChatRole::kUser, "A B");
  msg.images = {{3, a}};
  m5::ImageCache cache(1024 * 1024);
  m5::ImagePrompt one;
  m5::ImageRenderer renderer{v, 500, &one, &cache};
  const auto render = [&] {
    return chat.Render(ChatRequest({msg}), nullptr, &renderer);
  };
  const auto ids = render();
  const auto first = one.images.at(0).first;
  const Ids shape{10, 10, 12, 10, 10, 13};
  Check(ids.at(first - 1) == 3 &&
            std::equal(shape.begin(), shape.end(), ids.begin() + first) &&
            ids.at(first + shape.size()) != 4,
        "one trailing image precedes the text");
  Check(one.CacheIdentity(first).empty() &&
            one.CacheIdentity(first + 1).size() == 32,
        "image identity begins with the first image token");
  const auto first_pixels = one.images.at(0).Pixels(v);
  const auto& rgb = first_pixels->rgb;
  Check(
      rgb.size() == 56 * 56 * 3 &&
          std::abs(rgb[0] - (200.F / 255 - .48145466F) / .26862954F) < 1e-5 &&
          std::abs(rgb[1] + .45782750F / .26130258F) < 1e-5 &&
          std::abs(rgb.back() - (128.F / 255 - .40821073F) / .27577711F) < 1e-5,
      "cubic RGB and channel normalization");
  renderer.prompt = nullptr;
  Check(render() == ids && cache.Stats().hits == 1,
        "count path uses identical image tokens");
  auto numbered = ChatRequest({msg, msg});
  numbered.add_vision_id = true;
  const auto numbered_ids = chat.Render(numbered, nullptr, &renderer);
  std::string labels;
  chat.DecodeGenerated(numbered_ids, &labels);
  Check(labels.find("Picture 1: ") < labels.find("Picture 2: ") &&
            labels.find("Picture 2: ") != std::string::npos,
        "optional picture numbers continue across messages");
  msg.images = {{0, a}, {1, b}, {1, a}};
  m5::ImagePrompt three;
  renderer.prompt = &three;
  const auto multi = render();
  const auto second = three.images.at(1).first;
  Check(first == three.images.at(0).first && second > first + 6 &&
            three.images.at(2).first == second + 6 &&
            three.images.at(0).Pixels(v) == three.images.at(2).Pixels(v) &&
            three.images.at(1).Pixels(v) != three.images.at(0).Pixels(v),
        "interleaving and equal offsets preserve order");
  Check(std::ranges::equal(three.CacheIdentity(second), one.cache_identity) &&
            !std::ranges::equal(three.CacheIdentity(second + 1),
                                one.cache_identity),
        "prefix before the next image retains its identity");
  msg.images[1].bytes = a;
  m5::ImagePrompt other;
  renderer.prompt = &other;
  Check(render() == multi && other.cache_identity != three.cache_identity &&
            std::ranges::equal(other.CacheIdentity(second),
                               three.CacheIdentity(second)),
        "identical visual tokens do not alias different pixels");
  msg.role = ChatRole::kTool;
  renderer.prompt = nullptr;
  const auto tool = render();
  Check(std::ranges::count(tool, 10U) == 12, "images in tool results");
  msg.images[1].video = true;
  Rejects([&] { (void)render(); }, "still image", "video is unsupported");
  msg.images = {{3, a}, {0, b}};
  Rejects([&] { (void)render(); }, "offset", "backward image offsets");
  renderer.cancelled = [] { return true; };
  Rejects([&] { (void)render(); }, "cancelled", "cancel before decoding");
  renderer.cancelled = {};
  renderer.limit = 4;
  Rejects([&] { (void)render(); }, "context",
          "check expansion before encoding");
  renderer.cache = nullptr;
  renderer.limit = 500;
  msg.images = {{0, a}};
  m5::ImagePrompt uncached;
  renderer.prompt = &uncached;
  (void)render();
  const auto& span = uncached.images.at(0);
  Check(span.cached.expired() && span.Pixels(v)->digest == first_pixels->digest,
        "an evicted image is reconstructed from the request bytes");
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
  TestImages(chat);
  TestEffort();
  TestGenerated(tokenizer, chat);
  if (failures)
    std::cerr << failures << " failure(s)\n";
  return failures ? 1 : 0;
}
