#include "src/core/weight_tensors.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

#include "src/core/mapped_safetensors.hpp"

namespace gufo::core::weights {
namespace {

struct DTypeInfo {
  std::string_view name, lowercase;
  std::size_t bytes;
};
constexpr std::array<DTypeInfo, 6> kDTypes{{{"F32", "f32", 4},
                                            {"BF16", "bf16", 2},
                                            {"F16", "f16", 2},
                                            {"I64", "i64", 8},
                                            {"I32", "i32", 4},
                                            {"U8", "u8", 1}}};

}  // namespace

DType ParseDType(std::string_view name, ShardPolicy policy) {
  for (std::size_t i = 0; i < kDTypes.size(); ++i) {
    auto dtype = static_cast<DType>(i);
    if (policy.floating_point_only && dtype > DType::kF16)
      break;
    if (name == kDTypes[i].name ||
        (policy.allow_lowercase_dtype && name == kDTypes[i].lowercase))
      return dtype;
  }
  return DType::kUnknown;
}

std::string_view DTypeName(DType dtype) noexcept {
  const auto i = static_cast<std::size_t>(dtype);
  return i < kDTypes.size() ? kDTypes[i].name : "unknown";
}

std::size_t DTypeSize(DType dtype) noexcept {
  const auto i = static_cast<std::size_t>(dtype);
  return i < kDTypes.size() ? kDTypes[i].bytes : 0;
}

std::optional<std::size_t> Tensor::NumElements() const noexcept {
  return SafetensorsReader::Tensor::ElementCount(shape);
}

const Tensor* TensorStore::Find(std::string_view name) const noexcept {
  auto it = tensors_.lower_bound(name);
  return it != tensors_.end() && it->first == name ? &it->second : nullptr;
}

const Tensor& TensorStore::Require(std::string_view name, DType dtype,
                                   std::span<const std::uint64_t> shape) const {
  const auto* tensor = Find(name);
  if (!tensor)
    throw std::runtime_error("missing tensor " + std::string(name));
  if (tensor->dtype != dtype || !std::ranges::equal(tensor->shape, shape))
    throw std::runtime_error("unexpected dtype or shape for " +
                             std::string(name));
  return *tensor;
}

void MappedWeights::LoadShard(const std::filesystem::path& path,
                              ShardPolicy policy,
                              std::span<const std::string_view> prefixes) {
  auto shard = MappedSafetensors::Open(path, policy.hint, policy.header_limit);
  decltype(store->tensors_) pending;
  for (const auto& [name, entry] : shard.reader.header.members()) {
    if (name == "__metadata__" ||
        (!prefixes.empty() && !std::ranges::any_of(prefixes, [&](auto prefix) {
          return name.starts_with(prefix);
        })))
      continue;
    auto layout = policy.require_explicit_shape
                      ? SafetensorsReader::Decode(
                            entry,
                            [](const auto& number) {
                              auto v = number.as_size(SIZE_MAX);
                              if (v == SIZE_MAX)
                                throw std::runtime_error(
                                    "invalid safetensors dimension or offset");
                              return v;
                            })
                      : SafetensorsReader::DecodeOrScalar(entry);
    if (policy.f32_bf16_only && layout && layout->dtype != "F32" &&
        layout->dtype != "BF16") {
      if (!layout->InBounds(shard.reader.payload_size) ||
          !layout->Elements().value_or(0))
        throw std::runtime_error("invalid tensor layout for " + name);
      continue;
    }
    auto dtype = layout ? ParseDType(layout->dtype, policy) : DType::kUnknown;
    if (!layout || !layout->InBounds(shard.reader.payload_size) ||
        layout->begin == layout->end ||
        !layout->MatchesBytes(DTypeSize(dtype))) {
      if (policy.skip_invalid_entries)
        continue;
      throw std::runtime_error("invalid tensor layout or dtype for " + name);
    }
    if (!policy.allow_duplicates &&
        (pending.contains(name) || store->Find(name)))
      throw std::runtime_error("duplicate tensor " + name);
    pending.emplace(name, Tensor{name, dtype, std::move(layout->shape),
                                 shard.Payload() + layout->begin,
                                 layout->end - layout->begin});
  }
  if (pending.empty())
    throw std::runtime_error("no matching tensors in " + path.string());
  auto& m = *shard.mapping;
  mapped_regions.reserve(mapped_regions.size() + 1);
  mappings.push_back(std::move(shard.mapping));
  mapped_regions.push_back(
      {reinterpret_cast<const std::byte*>(m.data()), m.size(),
       static_cast<std::size_t>(shard.reader.payload_offset)});
  store->tensors_.merge(pending);
}

std::vector<MappedRegion> MappedWeights::RegionsFor(
    std::initializer_list<std::string_view> prefixes) const {
  std::vector<MappedRegion> result;
  if (!store)
    return result;
  const auto page_size = platform::SystemPageSize();
  if (page_size % 16 != 0)
    throw std::runtime_error("cannot determine mapped weight alignment");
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
        throw std::runtime_error("tensor exceeds its mapped shard");
      begin = std::min(begin, offset);
      end = std::max(end, offset + tensor.byte_count);
    }
    if (end != 0) {
      begin -= begin % page_size;
      result.push_back(
          {region.data + begin, end - begin, region.payload_offset % 16U});
    }
  }
  return result;
}

}  // namespace gufo::core::weights
