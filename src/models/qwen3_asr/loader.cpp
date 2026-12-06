#include "src/models/qwen3_asr/loader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "src/core/platform/mapped_file.hpp"
#include "src/core/safetensors_reader.hpp"

namespace gufo::models::qwen3_asr {
namespace {

DType ParseDType(std::string_view name) noexcept {
  if (name == "F32") {
    return DType::kF32;
  }
  if (name == "BF16") {
    return DType::kBF16;
  }
  if (name == "F16") {
    return DType::kF16;
  }
  if (name == "I64") {
    return DType::kI64;
  }
  if (name == "I32") {
    return DType::kI32;
  }
  if (name == "U8") {
    return DType::kU8;
  }
  return DType::kUnknown;
}

bool LoadSafetensors(const std::filesystem::path& path, TensorStore* store,
                     std::vector<std::shared_ptr<void>>* mappings,
                     std::vector<MappedRegion>* regions, std::string* error) {
  std::string open_error;
  auto mapping = platform::RawMappedFile::OpenShared(
      path, platform::MapHint::kSequential, &open_error);
  if (!mapping || mapping->size < 8U) {
    if (error != nullptr && !open_error.empty())
      *error = "cannot open " + path.string() + ": " + open_error;
    return false;
  }
  const auto* bytes = static_cast<const std::byte*>(mapping->data);
  core::SafetensorsReader reader;
  try {
    reader = core::SafetensorsReader::Read(bytes, mapping->size);
  } catch (const std::exception&) {
    return false;
  }
  const auto payload_offset = reader.payload_offset;
  const std::size_t before = store->size();
  for (const auto& [name, specification] : reader.header.members()) {
    if (name == "__metadata__" || !specification.is_object()) {
      continue;
    }
    auto layout = core::SafetensorsReader::DecodeOrScalar(specification);
    if (!layout) {
      continue;
    }
    const auto dtype = ParseDType(layout->dtype);
    if (!layout->InBounds(reader.payload_size) ||
        layout->begin == layout->end ||
        !layout->MatchesBytes(DTypeSize(dtype))) {
      continue;
    }
    Tensor tensor{.name = name,
                  .dtype = dtype,
                  .shape = std::move(layout->shape),
                  .data = bytes + payload_offset + layout->begin,
                  .byte_count = layout->end - layout->begin};
    if (!store->Add(std::move(tensor))) {
      return false;
    }
  }
  if (store->size() == before) {
    return false;
  }
  regions->push_back({
      .data = bytes,
      .size = mapping->size,
      .payload_offset = static_cast<std::size_t>(payload_offset),
  });
  mappings->push_back(std::move(mapping));
  return true;
}

}  // namespace

std::vector<MappedRegion> LoadResult::RegionsFor(
    std::initializer_list<std::string_view> prefixes) const {
  std::vector<MappedRegion> result;
  if (!store)
    return result;
  const auto system_page_bytes = platform::SystemPageSize();
  if (system_page_bytes % 16 != 0)
    throw std::runtime_error("ASR cannot determine mapped weight alignment");
  const auto page_bytes = static_cast<std::size_t>(system_page_bytes);
  for (const auto& region : mapped_regions) {
    std::size_t begin = region.size, end = 0;
    const auto base = reinterpret_cast<std::uintptr_t>(region.data);
    for (const auto& [name, tensor] : store->tensors_) {
      if (!std::ranges::any_of(
              prefixes, [&](auto prefix) { return name.starts_with(prefix); }))
        continue;
      const auto address = reinterpret_cast<std::uintptr_t>(tensor.data);
      if (address < base || address - base >= region.size)
        continue;
      const auto offset = address - base;
      if (tensor.byte_count > region.size - offset)
        throw std::runtime_error("ASR tensor exceeds its mapped shard");
      begin = std::min(begin, offset);
      end = std::max(end, offset + tensor.byte_count);
    }
    if (end == 0)
      continue;
    // Keep mapping fallback page aligned; all tensor offsets retain the
    // original shard's alignment modulo 16 for the copied representation.
    begin -= begin % page_bytes;
    result.push_back(
        {region.data + begin, end - begin, region.payload_offset % 16U});
  }
  return result;
}

LoadResult LoadModelDirectory(const std::string& model_dir) {
  LoadResult result;
  result.store = std::make_unique<TensorStore>();
  const auto config = LoadModelConfigFromPath(model_dir);
  if (!config.has_value()) {
    result.error = "qwen3_asr: cannot parse " + model_dir + "/config.json";
    return result;
  }
  result.config = *config;
  if (!IsSupportedModelConfig(result.config)) {
    result.error = "qwen3_asr: expected the Qwen3-ASR-1.7B BF16 configuration";
    return result;
  }

  const std::filesystem::path root(model_dir);
  for (const std::string_view shard : {"model-00001-of-00002.safetensors",
                                       "model-00002-of-00002.safetensors"}) {
    const std::filesystem::path path = root / shard;
    std::string load_error;
    if (!LoadSafetensors(path, result.store.get(), &result.mappings,
                         &result.mapped_regions, &load_error)) {
      result.error = "qwen3_asr: cannot load " + path.string();
      if (!load_error.empty())
        result.error += ": " + load_error;
      return result;
    }
  }
  result.ok = true;
  return result;
}

bool LooksLikeQwen3Asr(const std::string& model_dir) {
  const auto config = LoadModelConfigFromPath(model_dir);
  return config.has_value() && IsSupportedModelConfig(*config);
}

}  // namespace gufo::models::qwen3_asr
