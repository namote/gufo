#include "src/core/text/model_artifact.hpp"

#include <system_error>

#include "src/core/config_schema.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/text/model_registry.hpp"

namespace gufo::cli {

std::unique_ptr<core::GgufReader> OpenModelArtifact(
    const std::filesystem::path& path, std::string* error) {
  std::error_code ec;
  if (!std::filesystem::is_directory(path, ec)) {
    auto reader = core::GgufReader::OpenFile(path, error);
    if (reader && reader->FindMetadata(quant::exl3::kCheckpointKey)) {
      if (error)
        *error =
            "EXL3 metadata sidecar files are not supported; pass the EXL3 "
            "pack directory";
      return nullptr;
    }
    return reader;
  }
  std::string model_type;
  try {
    const auto config = json::parse_file(path / "config.json", SIZE_MAX,
                                         json::ParseMode::kUtf8);
    model_type = gufo::config::Member(
                     gufo::config::Member(config, "text_config"), "model_type")
                     .require_string();
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
  for (const auto& factory : server::TextModelEntries())
    if (factory.open_native && factory.native_type == model_type)
      return factory.open_native(path, error);
  if (error)
    *error = "unsupported EXL3 pack directory (text_config.model_type \"" +
             model_type + "\")";
  return nullptr;
}

}  // namespace gufo::cli
