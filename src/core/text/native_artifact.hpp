#ifndef GUFO_CORE_TEXT_NATIVE_ARTIFACT_HPP_
#define GUFO_CORE_TEXT_NATIVE_ARTIFACT_HPP_

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"

namespace gufo::cli {

/// How a model package recognises a checkpoint directory. The directory's
/// `manifest` file (config.json, params.json, ...) is parsed once and shown
/// to `recognizes`, a shape rule owned by the package. `open` returns the
/// metadata reader whose general.architecture names the package's entry.
struct NativeArtifact {
  std::string_view manifest;
  bool (*recognizes)(const json::Value& manifest){};
  std::unique_ptr<core::GgufReader> (*open)(const std::filesystem::path&,
                                            std::string*){};
};

/// Opens `directory` with the one candidate that recognises it. No match,
/// more than one match, or an unreadable manifest returns nullptr with
/// `error` set.
[[nodiscard]] std::unique_ptr<core::GgufReader> OpenNativeArtifact(
    const std::filesystem::path& directory,
    std::span<const NativeArtifact* const> candidates, std::string* error);

/// text_config.model_type of a Hugging Face config.json; empty when absent.
[[nodiscard]] std::string_view HfTextModelType(const json::Value& config);

}  // namespace gufo::cli

#endif  // GUFO_CORE_TEXT_NATIVE_ARTIFACT_HPP_
