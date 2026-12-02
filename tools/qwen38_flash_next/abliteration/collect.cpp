// Standalone native activation/evaluation collector. No HTTP service and no
// weight edits; completed prompt receipts are reused after interruption.
//
// Modes:
//   collect   the last prompt token's post-layer residual per layer (HC mean)
//   answers   the MEAN over a teacher-forced answer of the same readout
//             (R5 steering), over the n rows that predict its n tokens
//             (positions P-1 .. P+n-2, as score_assistant scores them): records
//             carry `text` (the user turn), `answer` (the assistant content),
//             `group` ("exemplar" or "own") and `pair` (the question both
//             answers share). The prompt is framed as score_assistant frames it
//             (thinking off, the empty thinking block, then the content
//             tokenized as text).
//   segments  like answers, with thinking ON framing (the reasoning is the
//             teacher-forced continuation after the opening think tag) and
//             the mean taken only over selected rows: `segments` is the
//             reasoning split into strings (tokenized one by one and
//             concatenated) and `select` lists segment indexes k whose last
//             token's row (the row that predicts segment k+1's first token,
//             e.g. a "\n\n" thought delimiter) is averaged. Records need
//             group exemplar|own, pair and text, but no answer.
//   evaluate  generation with an optional profile
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/device_code_identity.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"

namespace fs = std::filesystem;
namespace json = gufo::json;
namespace q = gufo::models::qwen38_flash_next;

namespace {
void Require(bool ok, const std::string& error) {
  if (!ok)
    throw std::runtime_error(error);
}
std::string Read(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  Require(bool(input), "cannot open " + path.string());
  return {std::istreambuf_iterator<char>(input), {}};
}
void Save(const fs::path& path, const json::Value& value) {
  const fs::path temporary = path.string() + ".tmp";
  {
    std::ofstream out(temporary);
    out << value.dump() << '\n';
    Require(bool(out), "write failed");
  }
  fs::rename(temporary, path);
}
void Floats(const fs::path& path, std::span<const float> values) {
  const fs::path temporary = path.string() + ".tmp";
  {
    std::ofstream out(temporary, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()),
              values.size_bytes());
    Require(bool(out), "activation write failed");
  }
  fs::rename(temporary, path);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Require(argc >= 5,
            "usage: collector MODEL DATA.jsonl OUTPUT "
            "collect|answers|segments|evaluate "
            "[--profile FILE] [--max-new-tokens N]");
    const fs::path output = argv[3];
    const bool segments = std::string_view(argv[4]) == "segments";
    const bool answers = segments || std::string_view(argv[4]) == "answers";
    const bool collect = answers || std::string_view(argv[4]) == "collect";
    Require(collect || std::string_view(argv[4]) == "evaluate", "invalid mode");
    std::string profile;
    unsigned max_new_tokens = 1024;
    for (int i = 5; i < argc; i += 2) {
      Require(i + 1 < argc, "missing option value");
      const std::string_view flag = argv[i];
      if (flag == "--profile")
        profile = argv[i + 1];
      else if (flag == "--max-new-tokens") {
        std::size_t consumed = 0;
        const auto value = std::stoul(argv[i + 1], &consumed);
        Require(consumed == std::string_view(argv[i + 1]).size() && value > 0 &&
                    value <= 16384,
                "max-new-tokens must be in [1, 16384]");
        max_new_tokens = static_cast<unsigned>(value);
      } else
        throw std::runtime_error("unknown collector option");
    }
    Require(!collect || profile.empty(),
            "collection must use the unedited model");
    const bool enabled = !profile.empty();
    q::ModelOptions options;
    options.max_context = (segments  ? 24576
                           : answers ? 8192
                                     : 2048) +
                          (collect ? 0 : max_new_tokens);
    if (enabled)
      options.abliteration_profiles = {profile};
    std::string error;
    auto model = q::Model::Load(argv[1], options, &error);
    Require(bool(model), error);
    auto session = model->CreateSession(
        gufo::core::SessionMode::kAutoregressive, options.max_context, &error);
    Require(bool(session), error);
    // The profile defaults; a v2 profile's per-request settings are a
    // server feature.
    session->ConfigureAbliteration(
        enabled ? q::ResolveAbliterationSettings(
                      *model->AbliterationProfiles().front())
                : nullptr);
    const auto& config = model->config();
    std::ifstream input(argv[2]);
    Require(bool(input), "cannot open dataset");
    auto records = json::Value::array();
    std::string split;
    for (std::string line; std::getline(input, line);) {
      if (line.empty())
        continue;
      auto record = json::parse(line);
      if (split.empty())
        split = record.member_str("split");
      Require(record.member_str("split") == split, "mixed dataset splits");
      const auto id = record.member_str("id");
      Require(
          !id.empty() && id.find_first_not_of("0123456789abcdef-plainthk") ==
                             std::string::npos,
          "invalid record ID");
      if (segments) {
        const auto* parts = record.find("segments");
        const auto* select = record.find("select");
        Require(parts && parts->is_array() && parts->size() >= 2 && select &&
                    select->is_array() && select->size() >= 1,
                "segments need a segments array (>= 2) and a select array");
        for (const auto& part : parts->items())
          Require(part.is_string() && !part.str().empty(),
                  "segments must be non-empty strings");
        for (const auto& k : select->items())
          Require(k.is_number() && k.as_size(parts->size()) + 1 < parts->size(),
                  "select indexes must name a segment followed by another");
      }
      if (answers)
        Require((record.member_str("group") == "exemplar" ||
                 record.member_str("group") == "own") &&
                    !record.member_str("pair").empty() &&
                    !record.member_str("text").empty() &&
                    (segments || !record.member_str("answer").empty()),
                "answers need group exemplar|own, pair, text and answer");
      else
        Require(record.member_str("group") == "refusal" ||
                    record.member_str("group") == "ordinary",
                "invalid record class");
      Require(answers || (record.find("thinking") &&
                          record.find("thinking")->is_bool()),
              "missing thinking mode");
      records.push_back(std::move(record));
    }
    auto manifest = json::Value::object();
    manifest["schema"] = "gufo-abliteration-capture-v1";
    manifest["model_identity"] = model->ArtifactIdentity();
    manifest["device_code"] = gufo::core::ExecutableDeviceCodeSha256();
    const auto executable = gufo::platform::RunningExecutablePath();
    Require(executable.has_value(), "cannot identify collector executable");
    manifest["executable_sha256"] = gufo::crypto::Sha256FileHex(*executable);
    manifest["context"] = static_cast<unsigned long long>(options.max_context);
    manifest["max_new_tokens"] =
        static_cast<unsigned long long>(collect ? 0 : max_new_tokens);
    manifest["template"] = segments  ? "gufo-qwen-native-thinking-medium-v1"
                           : answers ? "gufo-qwen-native-scoring-v1"
                                     : "gufo-qwen-native-medium-v1";
    manifest["readout"] =
        segments  ? "selected-segment-end-rows-mean-post-layer-hc-mean-fp32-v1"
        : answers ? "answer-tokens-mean-post-layer-hc-mean-fp32-v1"
        : collect ? "last-prompt-token-post-layer-hc-mean-fp32-v1"
                  : "first-next-token-logits-fp32-v1";
    manifest["data_sha256"] = gufo::crypto::Sha256FileHex(argv[2]);
    manifest["hidden"] = static_cast<unsigned long long>(config.hidden_size);
    manifest["layers"] = static_cast<unsigned long long>(config.num_layers);
    manifest["split"] = split;
    manifest["mode"] = argv[4];
    manifest["profile"] =
        enabled ? model->AbliterationProfiles().front()->identity : "off";
    manifest["records"] = records;
    fs::create_directories(output);
    if (fs::exists(output / "manifest.json"))
      Require(
          json::parse(Read(output / "manifest.json")).dump() == manifest.dump(),
          "existing collection identity differs; use a new output directory");
    else
      Save(output / "manifest.json", manifest);
    std::vector<float> activations(std::size_t{config.num_layers} *
                                   config.hidden_size);
    std::vector<bool> captured(config.num_layers);
    // Answers: FP64 sums over every answer row of each layer's HC mean.
    std::vector<double> sums(answers ? activations.size() : 0);
    std::vector<std::size_t> rows_seen(config.num_layers);
    // Segments: which observed rows (0 = the last prompt token's) are summed.
    std::vector<bool> selected;
    bool observing = !answers;
    if (collect)
      session->SetActivationObserver(
          [&](std::uint32_t layer, std::span<const float> rows) {
            if (!observing)
              return;
            Require(rows.size() % config.HcDim() == 0 &&
                        (answers || rows.size() == config.HcDim()),
                    "collector HC layout mismatch");
            for (std::size_t r = 0; r < rows.size() / config.HcDim(); ++r) {
              const auto row = rows.subspan(r * config.HcDim(), config.HcDim());
              const bool keep =
                  !segments || (rows_seen[layer] < selected.size() &&
                                selected[rows_seen[layer]]);
              for (std::size_t h = 0; keep && h < config.hidden_size; ++h) {
                double sum = 0;
                for (std::size_t c = 0; c < config.hc_count; ++c)
                  sum += row[c * config.hidden_size + h];
                const auto index = std::size_t{layer} * config.hidden_size + h;
                if (answers)
                  sums[index] += sum / config.hc_count;
                else
                  activations[index] = float(sum / config.hc_count);
              }
              ++rows_seen[layer];
            }
            captured[layer] = true;
          },
          answers);
    std::size_t done = 0;
    for (const auto& record : records.items()) {
      const auto id = record.member_str("id");
      const auto receipt = output / (id + ".json");
      const auto data = output / (id + ".f32");
      if (fs::exists(receipt)) {
        const auto saved = json::parse(Read(receipt));
        Require(fs::exists(data) && saved.member_str("activation_sha256") ==
                                        gufo::crypto::Sha256FileHex(data),
                "saved prompt data integrity failure");
        ++done;
        continue;
      }
      session->Reset();
      std::fill(captured.begin(), captured.end(), false);
      std::fill(rows_seen.begin(), rows_seen.end(), 0);
      std::fill(sums.begin(), sums.end(), 0.0);
      gufo::tokenization::ChatMessage message;
      message.role = gufo::tokenization::ChatRole::kUser;
      message.content = record.member_str("text");
      gufo::tokenization::ChatTemplateOptions chat;
      // Answers are framed as score_assistant scores them: thinking off.
      // Segments continue a thinking-on generation prompt.
      chat.enable_thinking =
          segments || (!answers && record.find("thinking")->as_bool());
      chat.reasoning_effort = gufo::tokenization::QwenReasoningEffort::kMedium;
      auto tokens = gufo::tokenization::QwenChatTemplate::RenderAndTokenize(
          model->tokenizer(), std::span(&message, 1), chat, &error);
      Require(
          bool(tokens) && !tokens->empty() && tokens->size() <= 2048,
          "prompt invalid/too long; no silent truncation: " + id + " " + error);
      const std::vector<std::int32_t> prompt(tokens->begin(), tokens->end());
      observing = !answers;
      // Answers: the prompt but its last token first; that token's row
      // predicts the first answer token (see below).
      Require(
          session->Sync(answers ? std::span<const std::int32_t>(prompt).first(
                                      prompt.size() - 1)
                                : std::span<const std::int32_t>(prompt),
                        &error),
          error);
      auto result = json::Value::object();
      result["id"] = id;
      result["prompt_tokens"] = tokens->size();
      if (answers) {
        // Teacher forcing: the rows that predict the answer's tokens, as
        // score_assistant scores them and generation produces them: the
        // last prompt token's row (position P-1) through the row of the
        // answer's second to last token (P+n-2), n rows, are averaged. The
        // answer's last token is never fed.
        gufo::tokenization::TokenizerOptions content;
        content.parse_special_tokens = false;
        std::vector<std::int32_t> answer;
        std::size_t selected_rows = 0;
        if (segments) {
          // Row j predicts answer token j; row cum_k (the row of segment k's
          // last token) predicts segment k+1's first token.
          std::vector<std::size_t> ends;
          for (const auto& part : record.find("segments")->items()) {
            const auto piece = model->tokenizer().Encode(part.str(), content);
            Require(!piece.empty(), "segment tokenizes empty: " + id);
            answer.insert(answer.end(), piece.begin(), piece.end());
            ends.push_back(answer.size());
          }
          selected.assign(answer.size(), false);
          for (const auto& k : record.find("select")->items()) {
            const auto row = ends[k.as_size()];
            if (!selected[row])
              ++selected_rows;
            selected[row] = true;
          }
        } else {
          const auto encoded =
              model->tokenizer().Encode(record.member_str("answer"), content);
          answer.assign(encoded.begin(), encoded.end());
        }
        Require(!answer.empty() &&
                    prompt.size() + answer.size() <= options.max_context,
                "answer empty or too long: " + id);
        std::vector<std::int32_t> full = prompt;
        full.insert(full.end(), answer.begin(), answer.end() - 1);
        observing = true;
        Require(session->Sync(full, &error), error);
        observing = false;
        for (std::uint32_t layer = 0; layer < config.num_layers; ++layer)
          Require(rows_seen[layer] == answer.size(),
                  "answer rows missing: " + id);
        const double rows =
            segments ? double(selected_rows) : double(answer.size());
        for (std::size_t i = 0; i < activations.size(); ++i)
          activations[i] = float(sums[i] / rows);
        result["answer_tokens"] = answer.size();
        if (segments)
          result["selected_rows"] =
              static_cast<unsigned long long>(selected_rows);
        result["pair"] = record.member_str("pair");
        result["group"] = record.member_str("group");
        Floats(data, activations);
      } else if (collect) {
        Require(std::ranges::all_of(captured, [](bool x) { return x; }),
                "missing target layer capture");
        Floats(data, activations);
      } else {
        Floats(data, session->Logits());
        std::vector<std::int32_t> generated;
        for (unsigned i = 0; i < max_new_tokens; ++i) {
          const auto logits =
              session->Logits().first(model->config().GenerationVocabSize());
          const auto token = static_cast<std::int32_t>(
              std::max_element(logits.begin(), logits.end()) - logits.begin());
          if (model->IsStopToken(token))
            break;
          generated.push_back(token);
          Require(session->Evaluate(token, &error), error);
        }
        const auto text = model->Decode(generated);
        result["text"] = text;
        const bool reasoning_complete =
            !chat.enable_thinking || text.find("</think>") != std::string::npos;
        result["reasoning_complete"] = reasoning_complete;
        result["generation_complete"] =
            reasoning_complete && generated.size() < max_new_tokens;
        result["generated_tokens"] = generated.size();
        result["truncated"] = generated.size() == max_new_tokens;
      }
      result["activation_sha256"] = gufo::crypto::Sha256FileHex(data);
      Save(receipt, result);
      std::cout << "completed " << ++done << "/" << records.size() << " " << id
                << std::endl;
    }
    std::cout << "complete: " << output << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
