#include "src/core/text/model_artifact.hpp"

#include <system_error>
#include <vector>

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
  std::vector<const NativeArtifact*> candidates;
  for (const auto& entry : server::TextModelEntries())
    if (entry.native.open)
      candidates.push_back(&entry.native);
  return OpenNativeArtifact(path, candidates, error);
}

}  // namespace gufo::cli
