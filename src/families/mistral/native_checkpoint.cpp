#include "src/families/mistral/native_checkpoint.hpp"

#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "src/core/json_file.hpp"

namespace gufo::families::mistral {
namespace {

void RequireFile(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec))
    throw std::runtime_error("Mistral-native checkpoint lacks " +
                             path.string());
}

}  // namespace

NativeCheckpoint NativeCheckpoint::Open(
    const std::filesystem::path& directory) {
  NativeCheckpoint checkpoint;
  checkpoint.directory_ = directory;
  for (const auto name : {kParams, kTokenizer, kIndex})
    RequireFile(directory / name);
  std::set<std::string> shards;
  for (const auto& [tensor, file] :
       core::weights::ReadSafetensorsIndex(directory / kIndex))
    shards.insert(file);
  for (const auto& file : shards)
    RequireFile(directory / file);
  checkpoint.params_ =
      json::parse_file(directory / kParams, SIZE_MAX, json::ParseMode::kUtf8);
  (void)checkpoint.params_.require_object();
  return checkpoint;
}

core::weights::IndexedTensors NativeCheckpoint::Tensors() const {
  return core::weights::IndexedTensors::Read(directory_ / kIndex);
}

std::unique_ptr<core::GgufReader> NativeCheckpoint::Metadata(
    std::string_view architecture) const {
  const auto normal = directory_.lexically_normal();
  const auto name = (normal.has_filename() ? normal.filename()
                                           : normal.parent_path().filename())
                        .string();
  using V = core::GgufMetadataValue;
  using T = core::GgufValueType;
  std::vector<std::pair<std::string, V>> metadata;
  metadata.emplace_back("general.architecture", V{T::kString, architecture});
  metadata.emplace_back(
      "general.name",
      V{T::kString, std::string_view(name.empty() ? architecture : name)});
  return core::GgufReader::FromMetadata(std::move(metadata));
}

}  // namespace gufo::families::mistral
