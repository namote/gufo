#pragma once

#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "src/core/quant/exl3/device.hpp"
#include "src/core/weights/reencode.hpp"

namespace gufo::core::weights {
/// Source descriptors borrow the checkpoint. Permutations move whole 128-wide
/// Hadamard blocks; no compressed payload is duplicated on the host.
struct Exl3HostLinear {
  quant::exl3::DeviceLinear view;
  std::uint32_t shard{0};
  std::uint64_t trellis_offset{0}, suh_offset{0}, svh_offset{0};
  std::vector<std::uint32_t> input_blocks, output_blocks;
};

/// Non-owning view of a GGUF tensor or an EXL3 descriptor bank. `rows` x `cols`
/// follows the GGUF convention: cols (ne[0]) is the contiguous reduction
/// dimension, rows (ne[1]) the output dimension, and `experts` (ne[2]) stacks
/// whole matrices.
struct Matrix {
  const void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{1};
  std::uint64_t experts{1};
  std::uint64_t file_offset{0};  ///< Byte offset inside the owning shard.
  std::uint32_t shard{0};        ///< Mapped region index in the reader.
  std::string_view name;

  std::span<const Exl3HostLinear> exl3;
  std::uint32_t output_begin{0};  ///< View after the full output Hadamard.
  bool safetensors{false};
  bool memory_owned{false};

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] std::uint64_t ElementCount() const noexcept {
    return cols * rows * experts;
  }
  /// Encoded bytes of one row (`cols` elements) in this format.
  [[nodiscard]] std::size_t RowBytes() const noexcept {
    return exl3.empty() ? UploadedRowBytes(type, cols) : 0;
  }
  [[nodiscard]] std::size_t SizeBytes() const noexcept {
    return RowBytes() * rows * experts;
  }
  /// Base address of one stacked expert matrix.
  [[nodiscard]] const std::uint8_t* Expert(std::uint64_t e) const noexcept {
    if (!exl3.empty())
      return nullptr;
    return static_cast<const std::uint8_t*>(data) + RowBytes() * rows * e;
  }
};

/// One resident GGUF weight or compressed EXL3 descriptor bank.
struct DeviceTensor {
  void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint32_t cols{0};
  std::uint32_t rows{0};
  std::uint32_t experts{1};

  const quant::exl3::DeviceLinear* exl3{nullptr};  ///< Stable host descriptors.
  const quant::exl3::DeviceLinear* device_exl3{nullptr};
  std::uint32_t output_begin{0};

  const quant::exl3::ExpertFormat* exl3_format{nullptr};

  operator quant::exl3::ExpertBank() const noexcept {
    return {exl3, device_exl3, cols, rows, experts, exl3_format};
  }

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] bool has_rows() const noexcept {
    return data && !has_descriptor();
  }
  [[nodiscard]] bool has_descriptor() const noexcept { return exl3 != nullptr; }
  [[nodiscard]] std::optional<core::GgmlType> row_format() const noexcept {
    return has_descriptor() ? std::nullopt : std::optional{type};
  }
  [[nodiscard]] std::size_t EncodedRowBytes() const noexcept {
    return has_descriptor() ? 0 : UploadedRowBytes(type, cols);
  }
  [[nodiscard]] unsigned RowAlignment() const noexcept {
    return has_descriptor() ? quant::exl3::kHadamardSize : 1;
  }
  [[nodiscard]] bool is_full_descriptor() const noexcept {
    return exl3 && experts == 1 && !output_begin && rows == exl3->n &&
           cols == exl3->k;
  }
  [[nodiscard]] const float* f32() const noexcept {
    return static_cast<const float*>(data);
  }
};

}  // namespace gufo::core::weights
