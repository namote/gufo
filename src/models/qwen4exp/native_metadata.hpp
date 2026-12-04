#ifndef GUFO_MODELS_QWEN4EXP_NATIVE_METADATA_HPP_
#define GUFO_MODELS_QWEN4EXP_NATIVE_METADATA_HPP_
#include <filesystem>
#include <memory>
#include <string>

#include "src/core/gguf_reader.hpp"
namespace gufo::models::qwen4exp {
// File inputs keep their existing reader, except EXL3 metadata sidecars,
// which are rejected. Directory inputs must be a native Flash-Next EXL3 pack;
// failures never select a different weight source. Source identity:
// qwen::ValidateNativeSources and qwen::NativeArtifactIdentity.
std::unique_ptr<core::GgufReader> OpenArtifactMetadata(
    const std::filesystem::path& path, std::string* error = nullptr);
}  // namespace gufo::models::qwen4exp
#endif
