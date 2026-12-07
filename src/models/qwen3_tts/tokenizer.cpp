#include "src/models/qwen3_tts/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/json.hpp"
#include "src/families/qwen/control_tokens.hpp"
#include "src/families/qwen/qwen2_bpe.hpp"

namespace gufo::models::qwen3_tts {
namespace {

constexpr char kPairSeparator = '\0';
constexpr std::size_t kMaximumVocabularyBytes = 16U << 20U;
constexpr std::size_t kMaximumTokenizerConfigBytes = 1U << 20U;

struct Codepoint {
  std::uint32_t value{0};
  std::size_t begin{0};
  std::size_t end{0};
};

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::string ReadFile(const std::filesystem::path& path,
                     std::size_t maximum_bytes) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot open " + path.string());
  }
  input.seekg(0, std::ios::end);
  const std::streamoff size = input.tellg();
  if (size < 0 || static_cast<std::uint64_t>(size) > maximum_bytes) {
    throw std::runtime_error("unexpected file size for " + path.string());
  }
  input.seekg(0, std::ios::beg);
  std::string contents(static_cast<std::size_t>(size), '\0');
  input.read(contents.data(), size);
  if (!input) {
    throw std::runtime_error("cannot read " + path.string());
  }
  return contents;
}

std::string AppendCodepoint(std::uint32_t value) {
  std::string output;
  if (value <= 0x7FU) {
    output.push_back(static_cast<char>(value));
  } else if (value <= 0x7FFU) {
    output.push_back(static_cast<char>(0xC0U | (value >> 6U)));
    output.push_back(static_cast<char>(0x80U | (value & 0x3FU)));
  } else if (value <= 0xFFFFU) {
    output.push_back(static_cast<char>(0xE0U | (value >> 12U)));
    output.push_back(static_cast<char>(0x80U | ((value >> 6U) & 0x3FU)));
    output.push_back(static_cast<char>(0x80U | (value & 0x3FU)));
  } else {
    output.push_back(static_cast<char>(0xF0U | (value >> 18U)));
    output.push_back(static_cast<char>(0x80U | ((value >> 12U) & 0x3FU)));
    output.push_back(static_cast<char>(0x80U | ((value >> 6U) & 0x3FU)));
    output.push_back(static_cast<char>(0x80U | (value & 0x3FU)));
  }
  return output;
}

bool DecodeUtf8(std::string_view text, std::vector<Codepoint>* output,
                std::string* error) {
  output->clear();
  for (std::size_t index = 0; index < text.size();) {
    const std::size_t begin = index;
    const auto first = static_cast<unsigned char>(text[index++]);
    std::uint32_t value = 0;
    std::size_t continuation = 0;
    if (first <= 0x7FU) {
      value = first;
    } else if (first >= 0xC2U && first <= 0xDFU) {
      value = first & 0x1FU;
      continuation = 1;
    } else if (first >= 0xE0U && first <= 0xEFU) {
      value = first & 0x0FU;
      continuation = 2;
    } else if (first >= 0xF0U && first <= 0xF4U) {
      value = first & 0x07U;
      continuation = 3;
    } else {
      SetError(error, "Qwen3-TTS prompt is not valid UTF-8");
      return false;
    }
    if (continuation > text.size() - index) {
      SetError(error, "Qwen3-TTS prompt is not valid UTF-8");
      return false;
    }
    for (std::size_t offset = 0; offset < continuation; ++offset) {
      const auto next = static_cast<unsigned char>(text[index++]);
      if ((next & 0xC0U) != 0x80U) {
        SetError(error, "Qwen3-TTS prompt is not valid UTF-8");
        return false;
      }
      value = (value << 6U) | (next & 0x3FU);
    }
    if ((continuation == 1 && value < 0x80U) ||
        (continuation == 2 &&
         (value < 0x800U || (value >= 0xD800U && value <= 0xDFFFU))) ||
        (continuation == 3 && (value < 0x10000U || value > 0x10FFFFU))) {
      SetError(error, "Qwen3-TTS prompt is not valid UTF-8");
      return false;
    }
    output->push_back({value, begin, index});
  }
  return true;
}

std::string PairKey(std::string_view left, std::string_view right) {
  std::string key;
  key.reserve(left.size() + right.size() + 1);
  key.append(left);
  key.push_back(kPairSeparator);
  key.append(right);
  return key;
}

std::vector<std::string> SplitCodepoints(std::string_view text) {
  std::vector<Codepoint> points;
  std::string error;
  if (!DecodeUtf8(text, &points, &error)) {
    throw std::runtime_error("Qwen3-TTS tokenizer contains invalid UTF-8");
  }
  std::vector<std::string> result;
  result.reserve(points.size());
  for (const Codepoint& point : points) {
    result.emplace_back(text.substr(point.begin, point.end - point.begin));
  }
  return result;
}

}  // namespace

bool Tokenizer::Load(const std::filesystem::path& model_root, Tokenizer* output,
                     std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS tokenizer output is required");
    return false;
  }
  try {
    const json::Value vocabulary = json::parse(
        ReadFile(model_root / "vocab.json", kMaximumVocabularyBytes));
    const json::Value tokenizer_config = json::parse(ReadFile(
        model_root / "tokenizer_config.json", kMaximumTokenizerConfigBytes));
    if (!vocabulary.is_object() || !tokenizer_config.is_object()) {
      throw std::runtime_error("tokenizer JSON root must be an object");
    }

    Tokenizer tokenizer;
    for (const auto& [symbol, identifier] : vocabulary.members()) {
      if (!identifier.is_number()) {
        throw std::runtime_error("vocabulary ID must be numeric");
      }
      const std::size_t parsed = identifier.as_size();
      if (parsed > std::numeric_limits<std::uint32_t>::max() ||
          !tokenizer.vocab_.emplace(symbol, static_cast<std::uint32_t>(parsed))
               .second) {
        throw std::runtime_error("invalid or duplicate vocabulary entry");
      }
    }

    std::ifstream merges(model_root / "merges.txt");
    if (!merges) {
      throw std::runtime_error("cannot open " +
                               (model_root / "merges.txt").string());
    }
    std::uint32_t rank = 0;
    qwen::ReadQwen2Merges(merges, [&](const std::string& line) {
      const std::size_t separator = line.find(' ');
      if (separator == std::string::npos || separator == 0 ||
          separator + 1 == line.size()) {
        throw std::runtime_error("invalid tokenizer merge entry");
      }
      if (!tokenizer.merge_ranks_
               .emplace(PairKey(line.substr(0, separator),
                                line.substr(separator + 1)),
                        rank++)
               .second) {
        throw std::runtime_error("duplicate tokenizer merge entry");
      }
    });

    const json::Value* decoder = tokenizer_config.find("added_tokens_decoder");
    if (decoder == nullptr || !decoder->is_object()) {
      throw std::runtime_error("missing added_tokens_decoder");
    }
    for (const auto& [identifier, specification] : decoder->members()) {
      if (!specification.is_object()) {
        throw std::runtime_error("invalid added token specification");
      }
      std::size_t consumed = 0;
      const unsigned long parsed = std::stoul(identifier, &consumed);
      const std::string content = specification.member_str("content");
      if (consumed != identifier.size() || content.empty() ||
          parsed > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("invalid added token");
      }
      const auto id = static_cast<std::uint32_t>(parsed);
      if (!tokenizer.added_tokens_.emplace(content, id).second) {
        throw std::runtime_error("duplicate added token");
      }
      tokenizer.added_alternatives_.push_back({content, id});
    }
    std::ranges::sort(tokenizer.added_alternatives_,
                      [](const AddedToken& left, const AddedToken& right) {
                        if (left.content.size() != right.content.size()) {
                          return left.content.size() > right.content.size();
                        }
                        return left.content < right.content;
                      });

    std::uint32_t extra = 0;
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
      const bool visible = (byte >= '!' && byte <= '~') ||
                           (byte >= 0xA1U && byte <= 0xACU) ||
                           (byte >= 0xAEU && byte <= 0xFFU);
      tokenizer.byte_encoder_[byte] =
          AppendCodepoint(visible ? byte : 256U + extra++);
    }
    *output = std::move(tokenizer);
    return true;
  } catch (const std::exception& exception) {
    SetError(error, "Qwen3-TTS tokenizer load failed: " +
                        std::string(exception.what()));
    return false;
  }
}

bool Tokenizer::ApplyBpe(std::string_view piece,
                         std::vector<std::uint32_t>* ids,
                         std::string* error) const {
  std::string encoded;
  for (const unsigned char byte : piece) {
    encoded.append(byte_encoder_[byte]);
  }
  std::vector<std::string> symbols;
  try {
    symbols = SplitCodepoints(encoded);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
  while (symbols.size() > 1) {
    std::optional<std::uint32_t> best_rank;
    std::size_t best = 0;
    for (std::size_t index = 0; index + 1 < symbols.size(); ++index) {
      const auto found =
          merge_ranks_.find(PairKey(symbols[index], symbols[index + 1]));
      if (found != merge_ranks_.end() &&
          (!best_rank.has_value() || found->second < *best_rank)) {
        best_rank = found->second;
        best = index;
      }
    }
    if (!best_rank.has_value()) {
      break;
    }
    const std::string left = symbols[best];
    const std::string right = symbols[best + 1];
    std::vector<std::string> merged;
    merged.reserve(symbols.size() - 1);
    for (std::size_t index = 0; index < symbols.size();) {
      if (index + 1 < symbols.size() && symbols[index] == left &&
          symbols[index + 1] == right) {
        merged.push_back(left + right);
        index += 2;
      } else {
        merged.push_back(std::move(symbols[index++]));
      }
    }
    symbols = std::move(merged);
  }
  for (const std::string& symbol : symbols) {
    const auto found = vocab_.find(symbol);
    if (found == vocab_.end()) {
      SetError(error, "Qwen3-TTS BPE symbol is absent from vocabulary");
      return false;
    }
    ids->push_back(found->second);
  }
  return true;
}

bool Tokenizer::EncodePlain(std::string_view text,
                            std::vector<std::uint32_t>* ids,
                            std::string* error) const {
  std::vector<std::string> pieces;
  try {
    pieces = qwen::Qwen2Pieces(text);
  } catch (const std::runtime_error& exception) {
    SetError(error, exception.what());
    return false;
  }
  for (const std::string& piece : pieces) {
    if (!ApplyBpe(piece, ids, error)) {
      return false;
    }
  }
  return true;
}

bool Tokenizer::Encode(std::string_view text, std::vector<std::uint32_t>* ids,
                       std::string* error) const {
  if (ids == nullptr) {
    SetError(error, "Qwen3-TTS token output is required");
    return false;
  }
  std::vector<Codepoint> validated;
  if (!DecodeUtf8(text, &validated, error)) {
    return false;
  }
  ids->clear();
  std::size_t start = 0;
  while (start < text.size()) {
    const AddedToken* selected = nullptr;
    std::size_t selected_offset = std::string_view::npos;
    for (const AddedToken& candidate : added_alternatives_) {
      const std::size_t offset = text.find(candidate.content, start);
      if (offset == std::string_view::npos) {
        continue;
      }
      if (selected == nullptr || offset < selected_offset ||
          (offset == selected_offset &&
           candidate.content.size() > selected->content.size())) {
        selected = &candidate;
        selected_offset = offset;
      }
    }
    if (selected == nullptr) {
      break;
    }
    if (selected_offset > start &&
        !EncodePlain(text.substr(start, selected_offset - start), ids, error)) {
      ids->clear();
      return false;
    }
    ids->push_back(selected->id);
    start = selected_offset + selected->content.size();
  }
  if (start < text.size() && !EncodePlain(text.substr(start), ids, error)) {
    ids->clear();
    return false;
  }
  return true;
}

bool Tokenizer::EncodeAssistantPrompt(std::string_view text,
                                      std::vector<std::uint32_t>* ids,
                                      std::string* error) const {
  std::string prompt;
  prompt.append(tokenization::kImStart).append("assistant\n").append(text);
  prompt.append(tokenization::kImEnd).append("\n");
  prompt.append(tokenization::kImStart).append("assistant\n");
  return Encode(prompt, ids, error);
}

bool Tokenizer::EncodeInstructionPrompt(std::string_view instruction,
                                        std::vector<std::uint32_t>* ids,
                                        std::string* error) const {
  std::string prompt;
  prompt.append(tokenization::kImStart).append("user\n").append(instruction);
  prompt.append(tokenization::kImEnd).append("\n");
  return Encode(prompt, ids, error);
}

bool Tokenizer::EncodeReferencePrompt(std::string_view text,
                                      std::vector<std::uint32_t>* ids,
                                      std::string* error) const {
  std::string prompt;
  prompt.append(tokenization::kImStart).append("assistant\n").append(text);
  prompt.append(tokenization::kImEnd).append("\n");
  return Encode(prompt, ids, error);
}

}  // namespace gufo::models::qwen3_tts
