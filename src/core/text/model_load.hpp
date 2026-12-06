#ifndef GUFO_CORE_TEXT_MODEL_LOAD_HPP_
#define GUFO_CORE_TEXT_MODEL_LOAD_HPP_

#include "src/core/gguf_identity.hpp"
#include "src/core/text/model_registry.hpp"

namespace gufo::server {

inline void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

inline bool DiskCacheEnabled(const TextDiskCacheConfig& config) noexcept {
  return !config.directory.empty();
}

bool LoadTextModel(const TextModelSpec&, LoadedTextModel&, std::string* error);

bool FingerprintArtifact(
    std::string_view label, const core::GgufReader& reader,
    std::string* fingerprint, std::string* error,
    std::string (*digest)(const core::GgufReader&) = core::GgufIdentityHex);

}  // namespace gufo::server

#endif  // GUFO_CORE_TEXT_MODEL_LOAD_HPP_
