#include "src/core/weights/row_shards.hpp"

#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

#include "src/core/json_file.hpp"
#include "src/core/platform/fs.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/core/safetensors_reader.hpp"

namespace gufo::core::weights {
namespace {

[[noreturn]] void Fail(const std::string& what) {
  throw std::runtime_error("row table: " + what);
}

std::uint64_t Integer(const json::Value& v) {
  const double x = v.as_double(-1);
  if (!v.is_number() || !std::isfinite(x) || x < 0 || x > 9e15 ||
      std::floor(x) != x)
    Fail("invalid tensor dimension or offset");
  return static_cast<std::uint64_t>(x);
}

constexpr std::string_view kIndex = "model.safetensors.index.json";

/// The header of one safetensors file, read without mapping its payload.
SafetensorsReader ReadHeader(const std::filesystem::path& path) {
  std::string error;
  const auto file = platform::OpenReadFile(path, &error);
  if (!platform::FileValid(file))
    Fail("cannot open " + path.string() + ": " + error);
  try {
    const auto size = platform::FileSizeBytes(file);
    if (!size)
      Fail("cannot size " + path.string());
    auto reader = SafetensorsReader::ReadHeader(
        *size, 256U << 20,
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

}  // namespace

RowShards FindRowShards(const std::filesystem::path& source,
                        std::string_view name) {
  std::error_code ec;
  std::filesystem::path index;
  std::filesystem::path single;
  if (std::filesystem::is_directory(source, ec)) {
    if (std::filesystem::is_regular_file(source / kIndex, ec))
      index = source / kIndex;
    else
      single = source / "model.safetensors";
  } else if (source.string().ends_with(".json")) {
    index = source;
  } else if (std::filesystem::is_regular_file(source.parent_path() / kIndex,
                                              ec)) {
    index = source.parent_path() / kIndex;
  } else {
    single = source;
  }

  // Tensor name -> file holding it.
  std::map<std::string, std::filesystem::path, std::less<>> where;
  std::map<std::filesystem::path, SafetensorsReader> headers;
  const auto header =
      [&](const std::filesystem::path& path) -> const SafetensorsReader& {
    auto it = headers.find(path);
    if (it == headers.end())
      it = headers.emplace(path, ReadHeader(path)).first;
    return it->second;
  };
  const std::string prefix(name);
  if (!index.empty()) {
    const auto json =
        json::parse_file(index, 64U << 20, json::ParseMode::kUtf8);
    const auto* map = json.find("weight_map");
    if (!map || !map->is_object())
      Fail(index.string() + " has no weight_map");
    for (const auto& [tensor, file] : map->members())
      if (tensor.starts_with(prefix) && file.is_string())
        where.emplace(tensor, index.parent_path() / file.str());
  } else {
    for (const auto& [tensor, entry] : header(single).header.members())
      if (tensor.starts_with(prefix))
        where.emplace(tensor, single);
  }

  // The tensor names in row order, all of them present.
  const auto names = ShardNames(prefix, ".weight", [&](const std::string& t) {
    return where.contains(t);
  });
  if (names.empty())
    Fail("no tensor " + prefix + ".weight or .shard_0.weight in " +
         source.string());
  std::size_t listed = 0;
  for (const auto& [tensor, file] : where)
    listed +=
        tensor == prefix + ".weight" ||
        (tensor.starts_with(prefix + ".shard_") && tensor.ends_with(".weight"));
  if (listed != names.size())
    Fail("shards of " + prefix + " are not numbered 0.." +
         std::to_string(names.size() - 1) + " without gaps");

  RowShards out;
  out.type = GgmlType::kBF16;
  std::map<std::filesystem::path, std::uint32_t> file_ids;
  for (const auto& tensor : names) {
    const auto& path = where.find(tensor)->second;
    const auto& reader = header(path);
    const auto* entry = reader.header.find(tensor);
    if (!entry)
      Fail(path.string() + " does not hold " + tensor);
    const auto layout = SafetensorsReader::Decode(*entry, Integer);
    if (!layout || layout->dtype != "BF16" || layout->shape.size() != 2 ||
        layout->shape[0] == 0 || layout->shape[1] == 0 ||
        !layout->MatchesBytes(2) || !layout->InBounds(reader.payload_size))
      Fail(tensor + " is not a complete BF16 matrix in " + path.string());
    if (out.width == 0)
      out.width = layout->shape[1];
    if (layout->shape[1] != out.width)
      Fail(tensor + " differs in width from the first shard");
    const auto [id, added] =
        file_ids.emplace(path, static_cast<std::uint32_t>(out.files.size()));
    if (added)
      out.files.push_back(path);
    out.shards.push_back({out.rows, layout->shape[0],
                          reader.payload_offset + layout->begin, id->second});
    out.rows += layout->shape[0];
  }
  return out;
}

}  // namespace gufo::core::weights
