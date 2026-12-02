#pragma once

#include <functional>
#include <iosfwd>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen {

// Qwen2Tokenizer normalizes ordinary text to NFC, then runs its Unicode
// pre-tokenization regex before byte-level BPE within each piece.
std::vector<std::string> Qwen2Pieces(std::string_view text);

// ASR has a versioned merges.txt, while TTS starts directly with a merge.
void ReadQwen2Merges(std::istream& input,
                     const std::function<void(const std::string&)>& consume);

}  // namespace gufo::models::qwen
