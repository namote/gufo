#include "src/models/qwen3_tts/loader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "src/core/platform/mapped_file.hpp"
#include "src/core/safetensors_reader.hpp"

namespace gufo::models::qwen3_tts {
namespace {

DType DTypeFromString(std::string_view name) {
  if (name == "F32" || name == "f32") {
    return DType::kF32;
  }
  if (name == "BF16" || name == "bf16") {
    return DType::kBF16;
  }
  if (name == "F16" || name == "f16") {
    return DType::kF16;
  }
  if (name == "I64" || name == "i64") {
    return DType::kI64;
  }
  if (name == "I32" || name == "i32") {
    return DType::kI32;
  }
  if (name == "U8" || name == "u8") {
    return DType::kU8;
  }
  return DType::kUnknown;
}

/// Parses one safetensors file, adding tensors to `store`.
/// Adds an ownership mapping to `mappings` if the file is usable.
bool LoadSafetensorsFile(const std::filesystem::path& path, TensorStore* store,
                         std::vector<std::shared_ptr<void>>* mappings,
                         std::vector<MappedRegion>* mapped_regions,
                         std::string* error) {
  std::string open_error;
  auto mapping = platform::RawMappedFile::OpenShared(
      path, platform::MapHint::kNone, &open_error);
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
  const std::size_t count_before = store->size();
  for (const auto& [name, value] : reader.header.members()) {
    if (name == "__metadata__" || !value.is_object()) {
      continue;
    }
    auto layout = core::SafetensorsReader::DecodeOrScalar(value);
    if (!layout) {
      continue;
    }
    const auto dtype = DTypeFromString(layout->dtype);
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
    store->Add(std::move(tensor));
  }
  if (store->size() == count_before) {
    return false;
  }
  mapped_regions->push_back(
      {.data = bytes,
       .size = static_cast<std::size_t>(mapping->size),
       .payload_offset = static_cast<std::size_t>(payload_offset)});
  mappings->push_back(std::move(mapping));
  return true;
}

}  // namespace

std::vector<MappedRegion> LoadResult::RegionsFor(
    std::string_view prefix) const {
  std::vector<MappedRegion> result;
  if (!store)
    return result;
  const auto page_size = platform::SystemPageSize();
  if (page_size % 16 != 0)
    throw std::runtime_error("TTS cannot determine mapped weight alignment");
  for (const auto& region : mapped_regions) {
    std::size_t begin = region.size, end = 0;
    const auto base = reinterpret_cast<std::uintptr_t>(region.data);
    for (const auto& tensor : store->tensors_) {
      if (!tensor.name.starts_with(prefix))
        continue;
      const auto address = reinterpret_cast<std::uintptr_t>(tensor.data);
      if (address < base || address - base >= region.size)
        continue;
      const auto offset = address - base;
      if (tensor.byte_count > region.size - offset)
        throw std::runtime_error("TTS tensor exceeds its mapped shard");
      begin = std::min(begin, offset);
      end = std::max(end, offset + tensor.byte_count);
    }
    if (end != 0) {
      begin -= begin % static_cast<std::size_t>(page_size);
      result.push_back(
          {region.data + begin, end - begin, region.payload_offset % 16U});
    }
  }
  return result;
}

LoadResult LoadModelDirectory(const std::string& model_dir) {
  LoadResult result;
  result.store = std::make_unique<TensorStore>();

  const auto config = LoadModelConfigFromPath(model_dir);
  if (!config.has_value()) {
    result.error = "qwen3_tts: cannot parse " + model_dir + "/config.json";
    return result;
  }
  result.config = *config;
  if (!IsSupportedModelConfig(result.config)) {
    result.error =
        "qwen3_tts: expected a supported 12Hz 1.7B CustomVoice, "
        "VoiceDesign, or Base model configuration";
    return result;
  }

  const std::filesystem::path root(model_dir);
  std::string load_error;
  if (!LoadSafetensorsFile(root / "model.safetensors", result.store.get(),
                           &result.mappings, &result.mapped_regions,
                           &load_error)) {
    result.error =
        "qwen3_tts: cannot load " + (root / "model.safetensors").string();
    if (!load_error.empty())
      result.error += ": " + load_error;
    return result;
  }
  const std::filesystem::path speech_weights =
      root / "speech_tokenizer" / "model.safetensors";
  load_error.clear();
  if (!LoadSafetensorsFile(speech_weights, result.store.get(), &result.mappings,
                           &result.mapped_regions, &load_error)) {
    result.error = "qwen3_tts: cannot load " + speech_weights.string();
    if (!load_error.empty())
      result.error += ": " + load_error;
    return result;
  }
  result.ok = true;
  return result;
}

bool LooksLikeQwen3Tts(const std::string& model_dir) {
  const auto config = LoadModelConfigFromPath(model_dir);
  return config.has_value() && IsSupportedModelConfig(*config);
}

}  // namespace gufo::models::qwen3_tts
