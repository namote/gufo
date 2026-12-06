#pragma once

#include <filesystem>
#include <fstream>

#include "src/core/json.hpp"

namespace gufo::json {

inline Value parse_file(const std::filesystem::path& path,
                        std::size_t maximum_bytes, ParseMode mode) {
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(path, error);
  if (error) {
    throw std::runtime_error("cannot stat JSON file " + path.string() + ": " +
                             error.message());
  }
  if (size > maximum_bytes) {
    throw std::runtime_error("JSON file exceeds size limit: " + path.string());
  }
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open JSON file " + path.string());
  }
  std::string bytes(static_cast<std::size_t>(size), '\0');
  if (!bytes.empty()) {
    stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  if (!stream ||
      stream.gcount() != static_cast<std::streamsize>(bytes.size())) {
    throw std::runtime_error("cannot read complete JSON file " + path.string());
  }
  return parse(bytes, mode);
}

}  // namespace gufo::json
