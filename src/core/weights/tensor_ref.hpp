#pragma once

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/exl3/device.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/core/weights/encoding.hpp"
#include "src/core/weights/gguf_binder.hpp"

namespace gufo::core::weights {

/// Non-owning reference to a mapped tensor. Consumers validate the exact
/// formats supported for each tensor role.
struct TensorRef {
  const void* data = nullptr;
  core::GgmlType type = core::GgmlType::kF32;
  std::size_t num_elements = 0;
  /// Bytes available from `data` to the end of its mapped storage region.
  /// Synthetic/in-process tensors default to unbounded trusted storage.
  std::size_t available_bytes = std::numeric_limits<std::size_t>::max();
  /// Set for an EXL3 projection: `data`
  /// is then its trellis and `type` carries no meaning; consumers branch on
  /// this before looking at `type`.
  const quant::exl3::DeviceLinear* exl3 = nullptr;

  [[nodiscard]] bool empty() const noexcept {
    return data == nullptr || num_elements == 0;
  }

  [[nodiscard]] std::size_t EncodedSizeBytes() const noexcept {
    return gufo::quant::EncodedSizeBytes(type, num_elements);
  }

  [[nodiscard]] bool FitsAvailableStorage() const noexcept {
    const std::size_t encoded_bytes = EncodedSizeBytes();
    return encoded_bytes != 0 && encoded_bytes <= available_bytes;
  }

  [[nodiscard]] float Get(std::size_t index) const noexcept {
    if (type == core::GgmlType::kF32) {
      return static_cast<const float*>(data)[index];
    }
    if (type == core::GgmlType::kBF16) {
      const auto u16 = static_cast<const std::uint16_t*>(data)[index];
      const std::uint32_t u32 = static_cast<std::uint32_t>(u16) << 16;
      float f = 0.0F;
      std::memcpy(&f, &u32, sizeof(float));
      return f;
    }
    if (type == core::GgmlType::kF16) {
      return gufo::quant::Fp16ToFloat(
          static_cast<const std::uint16_t*>(data)[index]);
    }
    if (type == core::GgmlType::kQ8_K) {
      constexpr std::size_t kBlockSize = 256;
      const std::size_t block_idx = index / kBlockSize;
      const std::size_t pos = index % kBlockSize;
      const auto* block =
          reinterpret_cast<const gufo::quant::block_q8_K*>(data) + block_idx;
      return block->d * static_cast<float>(block->qs[pos]);
    }
    if (type == core::GgmlType::kQ8_0) {
      // Q8_0 block: fp16 scale + 32 int8 values (QK=32, 34 bytes).
      constexpr std::size_t kBlockSize = 32;
      const std::size_t block_idx = index / kBlockSize;
      const std::size_t pos = index % kBlockSize;
      const auto* block =
          reinterpret_cast<const gufo::quant::block_q8_0*>(data) + block_idx;
      return gufo::quant::Fp16ToFloat(block->d) *
             static_cast<float>(block->qs[pos]);
    }
    if (quant::SupportsBlockDot(type)) {
      const auto block = quant::QuantizedBlockElements(type);
      float values[256];
      const auto* bytes =
          static_cast<const std::uint8_t*>(data) +
          (index / block) * quant::QuantizedRowBytes(type, block);
      quant::Dequantize(type, bytes, values, block);
      return values[index % block];
    }
    // Unsupported (or non-block-aligned) type: fail loudly instead of silently
    // returning 0.0F.
    assert(false && "TensorRef::Get: unsupported GgmlType");
    std::abort();
  }

  [[nodiscard]] std::span<const float> AsFloatSpan() const noexcept {
    if (type == core::GgmlType::kF32 && data != nullptr) {
      return {static_cast<const float*>(data), num_elements};
    }
    return {};
  }
};

inline TensorRef FindGgufTensor(const GgufReader& reader, std::string_view name,
                                std::span<const std::uint64_t> expected = {}) {
  const auto* info = reader.FindTensor(name);
  if (!info || !info->data)
    return {};
  if (!expected.empty() && !MatchesGgufShape(info->dimensions, expected))
    throw std::runtime_error("tensor shape mismatch: " + std::string(name));
  const auto location = reader.LocateData(info->data);
  return {.data = info->data,
          .type = info->type,
          .num_elements = info->ElementCount(),
          .available_bytes = location ? location->available_bytes : 0};
}

/// Validate native storage against the consuming kernel. EXL3 references use
/// k/n instead of GGML block widths.
inline void RequireTensor(const TensorRef& tensor, std::string_view name,
                          UploadRole role, std::size_t elements,
                          std::size_t row_elements = 0,
                          bool allow_exl3 = false) {
  const auto fail = [&](const char* why) {
    throw std::runtime_error(std::string(why) + ": " + std::string(name));
  };
  if (tensor.empty())
    fail("missing required tensor");
  if (tensor.exl3) {
    const auto& linear = *tensor.exl3;
    if (!allow_exl3 || std::size_t{linear.k} * linear.n != elements ||
        (row_elements && linear.k != row_elements))
      fail("invalid EXL3 tensor shape or role");
    return;
  }
  if (!UploadAccepts(role, tensor.type))
    fail("unsupported tensor type");
  if (tensor.num_elements != elements)
    fail("tensor shape mismatch");
  if (!tensor.FitsAvailableStorage())
    fail("invalid tensor storage");
  if (row_elements && quant::SupportsBlockDot(tensor.type) &&
      !quant::QuantizedRowBytes(tensor.type, row_elements))
    fail("quantized tensor row is not block aligned");
}

}  // namespace gufo::core::weights
