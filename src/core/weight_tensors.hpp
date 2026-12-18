#ifndef GUFO_CORE_WEIGHT_TENSORS_HPP_
#define GUFO_CORE_WEIGHT_TENSORS_HPP_

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "src/core/platform/mapped_file.hpp"

namespace gufo::core::weights {

enum class DType : std::uint8_t {
  kF32,
  kBF16,
  kF16,
  kI64,
  kI32,
  kU8,
  kUnknown
};

std::size_t DTypeSize(DType dtype) noexcept;

struct Tensor {
  std::string name;
  DType dtype{DType::kUnknown};
  std::vector<std::uint64_t> shape;
  const std::byte* data{};
  std::uint64_t byte_count{};

  std::optional<std::size_t> NumElements() const noexcept;
};

class TensorStore {
public:
  const Tensor* Find(std::string_view name) const noexcept;
  const Tensor& Require(std::string_view name, DType dtype,
                        std::span<const std::uint64_t> shape) const;
  std::size_t size() const noexcept { return tensors_.size(); }

private:
  friend struct MappedWeights;
  std::multimap<std::string, Tensor, std::less<>> tensors_;
};

struct MappedRegion {
  const std::byte* data{};
  std::size_t size{};
  std::size_t payload_offset{};
};

struct ShardPolicy {
  platform::MapHint hint{platform::MapHint::kNone};
  bool allow_lowercase_dtype{};
  bool allow_duplicates{};
  bool floating_point_only{};
  bool skip_invalid_entries{};
  bool require_explicit_shape{};
  // Validate offsets/shape of other dtypes, but bind only F32/BF16.
  bool f32_bf16_only{};
  std::uint64_t header_limit{UINT64_MAX};
};

/// The dtype a safetensors header names; kUnknown for any other name.
DType ParseDType(std::string_view name, ShardPolicy policy = {});
/// The safetensors name of `dtype`.
std::string_view DTypeName(DType dtype) noexcept;

struct MappedWeights {
  std::unique_ptr<TensorStore> store = std::make_unique<TensorStore>();
  std::vector<std::shared_ptr<platform::ReadOnlyMappedFile>> mappings;
  std::vector<MappedRegion> mapped_regions;

  // Limits inspection to selected prefixes. An empty list selects every entry.
  void LoadShard(const std::filesystem::path& path, ShardPolicy policy,
                 std::span<const std::string_view> prefixes = {});
  std::vector<MappedRegion> RegionsFor(
      std::initializer_list<std::string_view> prefixes) const;
  std::vector<MappedRegion> RegionsFor(std::string_view prefix) const {
    return RegionsFor({prefix});
  }
};

}  // namespace gufo::core::weights
#endif
