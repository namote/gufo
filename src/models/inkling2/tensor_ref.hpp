#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <string_view>

#include "src/core/weights/encoding.hpp"

namespace gufo::models::inkling2 {

using core::GgmlType;

using core::weights::kMxfp8Block;
using core::weights::kMxfp8E4m3;
using core::weights::kNvfp4;
using core::weights::kNvfp4BlockBytes;
using core::weights::kNvfp4BlockElements;
using core::weights::kUe8m0;
using core::weights::Nvfp4Bytes;

[[nodiscard]] constexpr std::string_view TypeName(GgmlType type) {
  return core::weights::WeightTypeName(type);
}
[[nodiscard]] constexpr bool IsSupportedType(GgmlType type) {
  return core::weights::UploadAccepts(
      core::weights::UploadRole::kBlockScaleExperts, type);
}

/// A tensor inside the mapped GGUF. Valid while the reader that produced it
/// is alive. `ne` is ggml order: `ne[0]` is the contiguous (input) dimension.
struct TensorRef {
  const void* data = nullptr;
  std::size_t size_bytes = 0;  // exact bytes the tensor occupies
  GgmlType type = GgmlType::kF32;
  std::array<std::uint64_t, 3> ne{1, 1, 1};
  std::uint32_t n_dims = 0;
  /// Set by RetypeDenseToQ8_0 (weights.hpp): the file holds this matrix as
  /// BF16 at `data`, while `type` (Q8_0) and `size_bytes` describe the copy
  /// the engine quantizes at load and uploads in its place. `data` then
  /// stays only the key of that device copy: host code must not read it as
  /// `type`.
  bool q8_from_bf16 = false;

  explicit operator bool() const { return data != nullptr; }
  [[nodiscard]] std::uint64_t Elements() const { return ne[0] * ne[1] * ne[2]; }
  [[nodiscard]] const float* F32() const {
    return static_cast<const float*>(data);
  }
};

}  // namespace gufo::models::inkling2
