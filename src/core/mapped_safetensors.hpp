#ifndef GUFO_CORE_MAPPED_SAFETENSORS_HPP_
#define GUFO_CORE_MAPPED_SAFETENSORS_HPP_

#include "src/core/platform/mapped_file.hpp"
#include "src/core/safetensors_reader.hpp"

namespace gufo::core {

struct MappedSafetensors {
  std::shared_ptr<platform::ReadOnlyMappedFile> mapping;
  SafetensorsReader reader;

  static SafetensorsReader ReadFile(
      const std::filesystem::path& path, platform::ReadOnlyMappedFile& mapping,
      std::uint64_t header_limit = UINT64_MAX,
      platform::MapHint hint = platform::MapHint::kSequential) {
    std::string error;
    auto file = platform::ReadOnlyMappedFile::Open(path, &error, hint);
    if (!file.valid())
      throw std::runtime_error("cannot open " + path.string() + ": " + error);
    auto reader =
        SafetensorsReader::Read(file.data(), file.size(), header_limit);
    mapping = std::move(file);
    return reader;
  }

  static MappedSafetensors Open(
      const std::filesystem::path& path,
      platform::MapHint hint = platform::MapHint::kNone,
      std::uint64_t header_limit = UINT64_MAX) {
    auto mapping = std::make_shared<platform::ReadOnlyMappedFile>();
    auto reader = ReadFile(path, *mapping, header_limit, hint);
    return {std::move(mapping), std::move(reader)};
  }

  const std::byte* Payload() const noexcept {
    return reinterpret_cast<const std::byte*>(mapping->data()) +
           reader.payload_offset;
  }
};

}  // namespace gufo::core

#endif
