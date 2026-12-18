#include "src/core/text/native_artifact.hpp"

#include <map>
#include <optional>
#include <system_error>

#include "src/core/json_file.hpp"

namespace gufo::cli {

std::unique_ptr<core::GgufReader> OpenNativeArtifact(
    const std::filesystem::path& directory,
    std::span<const NativeArtifact* const> candidates, std::string* error) {
  const auto fail = [&](std::string message) {
    if (error)
      *error = std::move(message);
    return nullptr;
  };
  // Each manifest is parsed once; an absent or unreadable one recognises
  // nothing, and its error is reported only when no candidate matches.
  std::map<std::string_view, std::optional<json::Value>> manifests;
  const NativeArtifact* chosen = nullptr;
  std::string names, unreadable;
  for (const auto* candidate : candidates) {
    auto [it, added] = manifests.try_emplace(candidate->manifest);
    if (added) {
      names += (names.empty() ? "" : ", ") + std::string(it->first);
      std::error_code ec;
      const auto path = directory / it->first;
      if (std::filesystem::is_regular_file(path, ec)) {
        try {
          it->second = json::parse_file(path, SIZE_MAX, json::ParseMode::kUtf8);
        } catch (const std::exception& e) {
          unreadable += std::string("; ") + e.what();
        }
      }
    }
    if (!it->second || !candidate->recognizes(*it->second))
      continue;
    if (chosen)
      return fail("more than one model package recognises " +
                  directory.string());
    chosen = candidate;
  }
  if (!chosen)
    return fail("no model package recognises the directory " +
                directory.string() + " (manifests: " + names + ")" +
                unreadable);
  return chosen->open(directory, error);
}

std::string_view HfTextModelType(const json::Value& config) {
  const auto* text = config.find("text_config");
  const auto* type = text ? text->find("model_type") : nullptr;
  return type && type->is_string() ? std::string_view(type->str())
                                   : std::string_view();
}

}  // namespace gufo::cli
