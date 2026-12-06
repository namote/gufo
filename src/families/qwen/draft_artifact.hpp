#ifndef GUFO_FAMILIES_QWEN_DRAFT_ARTIFACT_HPP_
#define GUFO_FAMILIES_QWEN_DRAFT_ARTIFACT_HPP_

#include <filesystem>

namespace gufo::speculative {
inline bool IsSafetensorsDraft(const std::filesystem::path& path) {
  std::error_code ec;
  return std::filesystem::is_directory(path, ec) ||
         path.extension() == ".safetensors";
}

}  // namespace gufo::speculative

#endif  // GUFO_FAMILIES_QWEN_DRAFT_ARTIFACT_HPP_
