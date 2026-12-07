#include "src/models/qwen3_tts/tokenizer.hpp"

#include <unicode/utf8.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/json.hpp"
#include "src/families/qwen/control_tokens.hpp"
#include "src/families/qwen/qwen2_bpe.hpp"

namespace gufo::models::qwen3_tts {
namespace {

constexpr std::size_t kMaximumVocabularyBytes = 16U << 20U;
constexpr std::size_t kMaximumTokenizerConfigBytes = 1U << 20U;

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

bool IsValidUtf8(std::string_view text) {
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
  for (std::size_t offset = 0; offset < text.size();) {
    UChar32 codepoint;
    U8_NEXT(bytes, offset, text.size(), codepoint);
    if (codepoint < 0)
      return false;
  }
  return true;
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
    tokenization::ByteBpe::Vocabulary entries;
    for (const auto& [symbol, identifier] : vocabulary.members()) {
      if (!identifier.is_number()) {
        throw std::runtime_error("vocabulary ID must be numeric");
      }
      const std::size_t parsed = identifier.as_size();
      if (parsed > std::numeric_limits<std::uint32_t>::max() ||
          !entries.emplace(symbol, static_cast<std::uint32_t>(parsed)).second) {
        throw std::runtime_error("invalid or duplicate vocabulary entry");
      }
    }

    std::ifstream merges(model_root / "merges.txt");
    if (!merges) {
      throw std::runtime_error("cannot open " +
                               (model_root / "merges.txt").string());
    }
    std::vector<tokenization::ByteBpe::Pair> pairs;
    qwen::ReadQwen2Merges(merges, [&](const std::string& line) {
      const std::size_t separator = line.find(' ');
      if (separator == std::string::npos || separator == 0 ||
          separator + 1 == line.size()) {
        throw std::runtime_error("invalid tokenizer merge entry");
      }
      pairs.emplace_back(line.substr(0, separator), line.substr(separator + 1));
    });
    if (!tokenizer.bpe_.Load(entries, pairs)) {
      throw std::runtime_error("duplicate tokenizer merge entry");
    }
    tokenizer.base_vocabulary_size_ = entries.size();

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

    *output = std::move(tokenizer);
    return true;
  } catch (const std::exception& exception) {
    SetError(error, "Qwen3-TTS tokenizer load failed: " +
                        std::string(exception.what()));
    return false;
  }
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
    if (!bpe_.EncodePiece(piece, ids)) {
      SetError(error, "Qwen3-TTS BPE symbol is absent from vocabulary");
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
  if (!IsValidUtf8(text)) {
    SetError(error, "Qwen3-TTS prompt is not valid UTF-8");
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
