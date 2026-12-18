#include "src/core/weights/safetensors_index.hpp"

#include <cmath>
#include <set>
#include <stdexcept>
#include <system_error>

#include "src/core/json_file.hpp"
#include "src/core/platform/fs.hpp"

namespace gufo::core::weights {
namespace {

std::uint64_t Integer(const json::Value& v) {
  const double x = v.as_double(-1);
  if (!v.is_number() || !std::isfinite(x) || x < 0 || x > 9e15 ||
      std::floor(x) != x)
    throw std::runtime_error("invalid safetensors dimension or offset");
  return static_cast<std::uint64_t>(x);
}

std::string Shape(std::span<const std::uint64_t> shape) {
  std::string text = "[";
  for (const auto d : shape)
    text += (text.size() > 1 ? "," : "") + std::to_string(d);
  return text + "]";
}

}  // namespace

std::map<std::string, std::string, std::less<>> ReadSafetensorsIndex(
    const std::filesystem::path& index) {
  const auto json = json::parse_file(index, SIZE_MAX, json::ParseMode::kUtf8);
  const auto* map = json.find("weight_map");
  if (!map || !map->is_object() || map->size() == 0)
    throw std::runtime_error(index.string() + " has no weight_map");
  std::map<std::string, std::string, std::less<>> files;
  for (const auto& [tensor, file] : map->members()) {
    if (!file.is_string() || file.str().empty() ||
        file.str().find_first_of("/\\") != std::string::npos ||
        file.str().find("..") != std::string::npos ||
        std::filesystem::path(file.str()).is_absolute())
      throw std::runtime_error("invalid shard name for " + tensor + " in " +
                               index.string());
    files.emplace(tensor, file.str());
  }
  return files;
}

SafetensorsReader ReadSafetensorsHeader(const std::filesystem::path& path,
                                        std::uint64_t header_limit) {
  std::string error;
  const auto file = platform::OpenReadFile(path, &error);
  if (!platform::FileValid(file))
    throw std::runtime_error("cannot open " + path.string() + ": " + error);
  try {
    const auto size = platform::FileSizeBytes(file);
    if (!size)
      throw std::runtime_error("cannot size " + path.string());
    auto reader = SafetensorsReader::ReadHeader(
        *size, header_limit,
        [file](std::uint64_t offset, void* out, std::size_t bytes) {
          std::error_code ec;
          return platform::ReadFullyAt(file, offset, out, bytes, bytes, ec);
        });
    platform::CloseFile(file);
    return reader;
  } catch (...) {
    platform::CloseFile(file);
    throw;
  }
}

IndexedTensors IndexedTensors::Read(const std::filesystem::path& index) {
  const auto names = ReadSafetensorsIndex(index);
  IndexedTensors out;
  std::map<std::string, std::uint32_t, std::less<>> ids;
  for (const auto& [tensor, file] : names)
    if (ids.emplace(file, static_cast<std::uint32_t>(ids.size())).second)
      out.files.push_back(index.parent_path() / file);
  for (const auto& [file, id] : ids) {
    const auto& path = out.files[id];
    const auto header = ReadSafetensorsHeader(path);
    for (const auto& [tensor, entry] : header.header.members()) {
      if (tensor == "__metadata__")
        continue;
      const auto listed = names.find(tensor);
      if (listed == names.end() || listed->second != file)
        throw std::runtime_error(path.string() + " holds " + tensor +
                                 ", which the index places elsewhere");
      auto layout = SafetensorsReader::Decode(entry, Integer);
      if (!layout)
        throw std::runtime_error("invalid tensor layout " + tensor + " in " +
                                 path.string());
      const auto dtype = ParseDType(layout->dtype);
      if (dtype == DType::kUnknown || layout->begin == layout->end ||
          !layout->MatchesBytes(DTypeSize(dtype)))
        throw std::runtime_error("invalid tensor extent " + tensor + " in " +
                                 path.string());
      out.tensors.emplace(tensor,
                          IndexedTensor{id, dtype, std::move(layout->shape),
                                        layout->begin, layout->end});
    }
  }
  for (const auto& [tensor, file] : names)
    if (!out.tensors.contains(tensor))
      throw std::runtime_error(file + " does not hold indexed tensor " +
                               tensor);
  return out;
}

std::vector<std::string> CheckClaims(const IndexedTensors& checkpoint,
                                     std::span<const ExpectedTensor> expected) {
  std::vector<std::string> problems;
  std::set<std::string_view> claimed;
  for (const auto& want : expected) {
    if (!claimed.insert(want.name).second) {
      problems.push_back("claimed twice: " + want.name);
      continue;
    }
    const auto it = checkpoint.tensors.find(want.name);
    if (it == checkpoint.tensors.end()) {
      problems.push_back("missing: " + want.name);
      continue;
    }
    const auto& have = it->second;
    if (have.dtype != want.dtype || have.shape != want.shape)
      problems.push_back(
          want.name + ": expected " + std::string(DTypeName(want.dtype)) +
          Shape(want.shape) + ", have " + std::string(DTypeName(have.dtype)) +
          Shape(have.shape));
  }
  for (const auto& [name, tensor] : checkpoint.tensors)
    if (!claimed.contains(name))
      problems.push_back("unclaimed: " + name);
  return problems;
}

}  // namespace gufo::core::weights
