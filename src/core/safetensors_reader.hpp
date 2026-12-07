#ifndef GUFO_CORE_SAFETENSORS_READER_HPP_
#define GUFO_CORE_SAFETENSORS_READER_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/json.hpp"

namespace gufo::core {

/// The index of one shard. The caller owns its payload and chooses which
/// tensors and dtypes to bind. Streaming callers only have to read the header.
struct SafetensorsReader {
  json::Value header;
  std::uint64_t payload_offset = 0;
  std::uint64_t payload_size = 0;

  struct Tensor {
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t begin = 0, end = 0;

    bool InBounds(std::uint64_t payload_size) const noexcept {
      return begin <= end && end <= payload_size;
    }

    static std::optional<std::uint64_t> ElementCount(
        std::span<const std::uint64_t> shape) noexcept {
      std::uint64_t count = 1;
      for (const auto dimension : shape) {
        if (dimension && count > UINT64_MAX / dimension)
          return std::nullopt;
        count *= dimension;
      }
      return count;
    }

    std::optional<std::uint64_t> Elements() const noexcept {
      return ElementCount(shape);
    }

    bool MatchesBytes(std::uint64_t element_bytes) const noexcept {
      const auto elements = Elements();
      return elements && element_bytes &&
             *elements <= UINT64_MAX / element_bytes && begin <= end &&
             end - begin == *elements * element_bytes;
    }
  };

  static SafetensorsReader Read(const void* data, std::size_t size,
                                std::uint64_t header_limit = UINT64_MAX) {
    if (size < 8)
      throw std::runtime_error("truncated safetensors header");
    const auto* bytes = static_cast<const char*>(data);
    const auto length = HeaderSize(bytes, size, header_limit);
    return Parse({bytes + 8, length}, size, json::ParseMode::kUtf8);
  }

  /// Read sequentially from byte zero. read(offset, destination, bytes) must
  /// fill the requested span and return true, or report a short read.
  template<class ReadAt>
  static SafetensorsReader ReadHeader(
      std::uint64_t size, std::uint64_t header_limit, ReadAt read,
      json::ParseMode mode = json::ParseMode::kUtf8) {
    std::array<char, 8> prefix{};
    if (size < 8 || !read(0, prefix.data(), prefix.size()))
      throw std::runtime_error("cannot read safetensors length");
    const auto length = HeaderSize(prefix.data(), size, header_limit);
    std::string bytes(length, '\0');
    if (!read(8, bytes.data(), length))
      throw std::runtime_error("cannot read safetensors header");
    return Parse(bytes, size, mode);
  }

  /// Decode selected entries on demand. Integer conversion stays with the
  /// caller because some existing formats impose a tighter metadata range.
  template<class Integer>
  static std::optional<Tensor> Decode(const json::Value& entry, Integer integer,
                                      bool allow_implicit_scalar = false) {
    const auto* shape = entry.find("shape");
    const auto* offsets = entry.find("data_offsets");
    if (!offsets || !offsets->is_array() || offsets->size() != 2 ||
        ((!shape || !shape->is_array()) && !allow_implicit_scalar))
      return std::nullopt;
    Tensor tensor;
    tensor.dtype = entry.member_str("dtype");
    if (shape && shape->is_array()) {
      for (const auto& dim : shape->items())
        tensor.shape.push_back(integer(dim));
    }
    tensor.begin = integer(offsets->items()[0]);
    tensor.end = integer(offsets->items()[1]);
    return tensor;
  }

  /// Loaders using the original permissive integer conversion treat missing
  /// shape as scalar and invalid integer values as zero.
  static std::optional<Tensor> DecodeOrScalar(const json::Value& entry) {
    return Decode(entry, [](const auto& v) { return v.as_size(); }, true);
  }

  // A strict shard validates every dense tensor and excludes overlapping
  // ranges. Packed shards also account for every payload byte.
  enum class Coverage { kDisjoint, kPacked };
  template<class Integer, class Format, class Bind>
  void VisitDense(Coverage coverage, Integer integer, Format format,
                  Bind bind) const {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (const auto& [name, entry] : header.members()) {
      if (name == "__metadata__")
        continue;
      auto layout = Decode(entry, integer);
      if (!layout)
        throw std::runtime_error("invalid tensor layout " + name);
      const auto [dtype, width] = format(layout->dtype);
      if (layout->begin == layout->end || !layout->InBounds(payload_size) ||
          !layout->MatchesBytes(width))
        throw std::runtime_error("invalid tensor extent " + name);
      ranges.emplace_back(layout->begin, layout->end);
      bind(name, dtype, std::move(*layout));
    }
    std::ranges::sort(ranges);
    std::uint64_t end = 0;
    for (const auto& [begin, next] : ranges) {
      if (begin < end)
        throw std::runtime_error("overlapping safetensors payloads");
      if (coverage == Coverage::kPacked && begin != end)
        throw std::runtime_error("noncontiguous safetensors payload");
      end = next;
    }
    if (coverage == Coverage::kPacked && end != payload_size)
      throw std::runtime_error("unexpected safetensors data");
  }

private:
  static std::size_t HeaderSize(const char* prefix, std::uint64_t size,
                                std::uint64_t limit) {
    std::uint64_t length = 0;
    for (unsigned i = 0; i < 8; ++i)
      length |= std::uint64_t{static_cast<unsigned char>(prefix[i])} << (8 * i);
    if (!length || length > size - 8 || length > limit || length > SIZE_MAX)
      throw std::runtime_error("invalid safetensors header size");
    return static_cast<std::size_t>(length);
  }

  static SafetensorsReader Parse(std::string_view text, std::uint64_t size,
                                 json::ParseMode mode) {
    auto header = json::parse(text, mode);
    if (!header.is_object())
      throw std::runtime_error("safetensors header must be an object");
    return {std::move(header), 8 + text.size(), size - 8 - text.size()};
  }
};

}  // namespace gufo::core
#endif  // GUFO_CORE_SAFETENSORS_READER_HPP_
