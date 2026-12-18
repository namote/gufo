#ifndef GUFO_MODELS_MISTRAL5_ARTIFACT_HPP_
#define GUFO_MODELS_MISTRAL5_ARTIFACT_HPP_

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include "src/core/gguf_reader.hpp"
#include "src/core/text/native_artifact.hpp"
#include "src/models/mistral5/native_checkpoint.hpp"

namespace gufo::models::mistral5 {

inline constexpr std::string_view kArchitecture = "mistral5";

/// Shape rule over params.json: a hybrid layer pattern with GDP mixers.
[[nodiscard]] bool Recognizes(const json::Value& params);

/// Opens a Mistral-native checkpoint directory: parses its params.json into
/// a Config and matches the weight map against the shard headers. Returns
/// metadata naming `kArchitecture`, or nullptr with `error` set.
[[nodiscard]] std::unique_ptr<core::GgufReader> OpenArtifactMetadata(
    const std::filesystem::path& directory, std::string* error);

inline constexpr cli::NativeArtifact kNativeArtifact{kParams, Recognizes,
                                                     OpenArtifactMetadata};

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_ARTIFACT_HPP_
