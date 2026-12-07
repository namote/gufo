#pragma once

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"

namespace gufo::core::weights {
// GGUF wire IDs used by the block-scaled expert kernels.
inline constexpr GgmlType kNvfp4 = static_cast<GgmlType>(40);
inline constexpr GgmlType kMxfp8E4m3 = static_cast<GgmlType>(1000);
inline constexpr GgmlType kUe8m0 = static_cast<GgmlType>(1001);
inline constexpr std::uint64_t kMxfp8Block = 32;
inline constexpr std::uint64_t kNvfp4BlockElements = 64;
inline constexpr std::uint64_t kNvfp4BlockBytes = 4 + kNvfp4BlockElements / 2;

constexpr std::uint64_t Nvfp4Bytes(std::uint64_t elements) {
  return elements % kNvfp4BlockElements == 0
             ? elements / kNvfp4BlockElements * kNvfp4BlockBytes
             : 0;
}

constexpr std::string_view WeightTypeName(GgmlType type) {
  if (type == kMxfp8E4m3)
    return "MXFP8_E4M3";
  if (type == kUe8m0)
    return "UE8M0";
  return type == kNvfp4 ? "NVFP4" : core::ToString(type);
}

enum class UploadRole : std::uint8_t {
  kTokenEmbedding,
  kOutputHead,
  kRoutedExperts,
  kDenseMatrix,
  kHcInject,
  kSsmGate,
  kRequantizeBf16,
  kWidenBf16,
  kDirectDense,        // Resident float, Q and IQ rows.
  kBlockScaleExperts,  // Also permits block-scaled FP4/FP8 banks.
  kMxExponent,
  kBlockDot,         // F32, BF16 or the packed GGML dot formats.
  kFloatVector,      // Direct float pointer.
  kFloatOrBf16,      // Widened vector.
  kSelectorBf16,     // Draft matrices read only as BF16.
  kSelectorMatrix,   // Draft selector projections, including Q8_0.
  kNextTokenMatrix,  // Prediction block decoded to BF16 once.
};

enum class UploadEncoding : std::uint8_t {
  kAsStored,
  kQ8_0,
  kNativeQ6K,
  kF32,
  kBF16,
  kUnsupported
};

[[nodiscard]] constexpr bool IsFloatWeight(core::GgmlType type) noexcept {
  using core::GgmlType;
  return type == GgmlType::kF32 || type == GgmlType::kBF16 ||
         type == GgmlType::kF16;
}

[[nodiscard]] constexpr bool KernelsRead(UploadRole role,
                                         core::GgmlType type) noexcept {
  using core::GgmlType;
  switch (role) {
    case UploadRole::kTokenEmbedding:
    case UploadRole::kOutputHead:
      return IsFloatWeight(type) || type == GgmlType::kQ8_0;
    case UploadRole::kRoutedExperts:
      return type == GgmlType::kQ4_K || type == GgmlType::kQ5_K ||
             type == GgmlType::kQ5_1 || type == GgmlType::kQ8_0;
    case UploadRole::kDenseMatrix:
      return IsFloatWeight(type) || type == GgmlType::kQ8_0;
    case UploadRole::kBlockDot:
      return type == GgmlType::kF32 || type == GgmlType::kBF16 ||
             quant::SupportsBlockDot(type);
    case UploadRole::kFloatVector:
      return type == GgmlType::kF32;
    case UploadRole::kFloatOrBf16:
      return type == GgmlType::kF32 || type == GgmlType::kBF16;
    case UploadRole::kSelectorMatrix:
      return type == GgmlType::kBF16 || type == GgmlType::kQ4_K ||
             type == GgmlType::kQ6_K || type == GgmlType::kQ8_0;
    case UploadRole::kSelectorBf16:
    case UploadRole::kNextTokenMatrix:
      return type == GgmlType::kBF16;
    case UploadRole::kWidenBf16:
      return type == GgmlType::kF32;
    case UploadRole::kDirectDense:
      return KernelsRead(UploadRole::kDenseMatrix, type) ||
             type == GgmlType::kQ4_K || type == GgmlType::kQ5_K ||
             type == GgmlType::kQ6_K || type == GgmlType::kQ5_0 ||
             type == GgmlType::kIQ4_NL || type == GgmlType::kIQ4_XS;
    case UploadRole::kBlockScaleExperts:
      return KernelsRead(UploadRole::kDirectDense, type) || type == kNvfp4 ||
             type == kMxfp8E4m3;
    case UploadRole::kMxExponent:
      return type == kUe8m0;
    case UploadRole::kRequantizeBf16:
      return type == GgmlType::kQ8_0;
    case UploadRole::kHcInject:
      return type == GgmlType::kF32;
    case UploadRole::kSsmGate:
      return type == GgmlType::kF32 || type == GgmlType::kF16;
  }
  return false;
}

[[nodiscard]] constexpr UploadEncoding UploadEncodingFor(
    UploadRole role, core::GgmlType type) noexcept {
  using core::GgmlType;
  if (KernelsRead(role, type))
    return UploadEncoding::kAsStored;
  switch (role) {
    case UploadRole::kTokenEmbedding:
      return type == GgmlType::kIQ4_NL || type == GgmlType::kQ6_K
                 ? UploadEncoding::kQ8_0
                 : UploadEncoding::kUnsupported;
    case UploadRole::kOutputHead:
      if (type == GgmlType::kQ6_K)
        return UploadEncoding::kNativeQ6K;
      return type == GgmlType::kIQ4_NL ? UploadEncoding::kQ8_0
                                       : UploadEncoding::kUnsupported;
    case UploadRole::kRoutedExperts:
      return type == GgmlType::kQ6_K ? UploadEncoding::kQ8_0
                                     : UploadEncoding::kUnsupported;
    case UploadRole::kDenseMatrix:
      // The dense kernel reads these packed rows after one more rounding to
      // Q8_0.
      return type == GgmlType::kQ5_K || type == GgmlType::kQ6_K
                 ? UploadEncoding::kQ8_0
                 : UploadEncoding::kUnsupported;
    case UploadRole::kWidenBf16:
      return type == GgmlType::kBF16 ? UploadEncoding::kF32
                                     : UploadEncoding::kUnsupported;
    case UploadRole::kDirectDense:
    case UploadRole::kBlockScaleExperts:
    case UploadRole::kMxExponent:
    case UploadRole::kBlockDot:
    case UploadRole::kFloatVector:
    case UploadRole::kFloatOrBf16:
      return UploadEncoding::kUnsupported;
    case UploadRole::kSelectorMatrix:
      return type == GgmlType::kF32 ? UploadEncoding::kBF16
                                    : UploadEncoding::kUnsupported;
    case UploadRole::kSelectorBf16:
      return type == GgmlType::kF32 || type == GgmlType::kQ4_K ||
                     type == GgmlType::kQ6_K || type == GgmlType::kQ8_0
                 ? UploadEncoding::kBF16
                 : UploadEncoding::kUnsupported;
    case UploadRole::kNextTokenMatrix:
      return KernelsRead(UploadRole::kBlockDot, type)
                 ? UploadEncoding::kBF16
                 : UploadEncoding::kUnsupported;
    case UploadRole::kRequantizeBf16:
      return type == GgmlType::kBF16 ? UploadEncoding::kQ8_0
                                     : UploadEncoding::kUnsupported;
    case UploadRole::kHcInject:
    case UploadRole::kSsmGate:
      // Exact: the stored values, decoded once (a few rows per layer).
      return type == GgmlType::kQ8_0 || type == GgmlType::kBF16 ||
                     type == GgmlType::kF16 || type == GgmlType::kQ5_K ||
                     type == GgmlType::kQ6_K
                 ? UploadEncoding::kF32
                 : UploadEncoding::kUnsupported;
  }
  return UploadEncoding::kUnsupported;
}

[[nodiscard]] constexpr bool UploadAccepts(UploadRole role,
                                           core::GgmlType type) noexcept {
  return UploadEncodingFor(role, type) != UploadEncoding::kUnsupported;
}

}  // namespace gufo::core::weights
