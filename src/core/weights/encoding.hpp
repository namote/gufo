#pragma once

#include <iterator>
#include <optional>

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

struct ExpertStorage {
  bool scale_required{}, exponents_required{};
};
constexpr ExpertStorage DescribeExpertStorage(GgmlType type) {
  return {type == kNvfp4, type == kMxfp8E4m3};
}
constexpr std::uint64_t ExtendedTensorBytes(GgmlType type,
                                            std::uint64_t elements) {
  if (type == kNvfp4)
    return Nvfp4Bytes(elements);
  return type == kMxfp8E4m3 || type == kUe8m0 ? elements : 0;
}
inline constexpr std::string_view kExpertExponentPairError =
    "MXFP8 gate/up and down must both be MXFP8";
inline constexpr std::string_view kExpertExponentShapeError =
    "MXFP8 gate/up and down require whole exponent blocks in every row";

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
  kMixerPackedCopy,  // Additional packed copy of a resident half matrix.
  kDraftHeadCopy,    // Supplemental rows for a native target head.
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
    case UploadRole::kMixerPackedCopy:
    case UploadRole::kDraftHeadCopy:
      return false;
    case UploadRole::kSsmGate:
      return type == GgmlType::kF32 || type == GgmlType::kF16;
  }
  return false;
}

namespace detail {
using enum UploadRole;
template<class... Role>
constexpr std::uint32_t Roles(Role... role) {
  return ((std::uint32_t{1} << static_cast<unsigned>(role)) | ...);
}

struct Reencoding {
  GgmlType stored;
  UploadEncoding resident;
  std::uint32_t roles;
};

// Source-format rules. Each role chooses one resident representation.
inline constexpr Reencoding kReencoding[] = {
    {GgmlType::kIQ4_NL, UploadEncoding::kQ8_0,
     Roles(kTokenEmbedding, kOutputHead)},
    {GgmlType::kQ6_K, UploadEncoding::kQ8_0,
     Roles(kTokenEmbedding, kRoutedExperts, kDenseMatrix, kDraftHeadCopy)},
    {GgmlType::kQ6_K, UploadEncoding::kNativeQ6K, Roles(kOutputHead)},
    {GgmlType::kQ5_K, UploadEncoding::kQ8_0, Roles(kDenseMatrix)},
    {GgmlType::kBF16, UploadEncoding::kQ8_0, Roles(kRequantizeBf16)},
    {GgmlType::kBF16, UploadEncoding::kF32,
     Roles(kWidenBf16, kHcInject, kSsmGate)},
    {GgmlType::kF16, UploadEncoding::kF32, Roles(kHcInject)},
    {GgmlType::kF16, UploadEncoding::kQ8_0, Roles(kMixerPackedCopy)},
    {GgmlType::kQ8_0, UploadEncoding::kF32, Roles(kHcInject, kSsmGate)},
    {GgmlType::kQ5_K, UploadEncoding::kF32, Roles(kHcInject, kSsmGate)},
    {GgmlType::kQ6_K, UploadEncoding::kF32, Roles(kHcInject, kSsmGate)},
    {GgmlType::kF32, UploadEncoding::kBF16,
     Roles(kSelectorMatrix, kSelectorBf16)},
    {GgmlType::kQ4_K, UploadEncoding::kBF16, Roles(kSelectorBf16)},
    {GgmlType::kQ6_K, UploadEncoding::kBF16, Roles(kSelectorBf16)},
    {GgmlType::kQ8_0, UploadEncoding::kBF16, Roles(kSelectorBf16)},
};

constexpr bool UniqueReencoding() {
  for (std::size_t i = 0; i < std::size(kReencoding); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (kReencoding[i].stored == kReencoding[j].stored &&
          (kReencoding[i].roles & kReencoding[j].roles))
        return false;
  return true;
}
static_assert(UniqueReencoding());
}  // namespace detail

[[nodiscard]] constexpr UploadEncoding UploadEncodingFor(
    UploadRole role, GgmlType type) noexcept {
  if (KernelsRead(role, type))
    return UploadEncoding::kAsStored;
  if (role == UploadRole::kNextTokenMatrix &&
      KernelsRead(UploadRole::kBlockDot, type))
    return UploadEncoding::kBF16;
  if (role > UploadRole::kDraftHeadCopy)
    return UploadEncoding::kUnsupported;
  const auto requested = detail::Roles(role);
  for (const auto& rule : detail::kReencoding)
    if (rule.stored == type && (rule.roles & requested))
      return rule.resident;
  return UploadEncoding::kUnsupported;
}

[[nodiscard]] constexpr GgmlType ResidentType(UploadEncoding encoding,
                                              GgmlType stored) noexcept {
  switch (encoding) {
    case UploadEncoding::kQ8_0:
      return GgmlType::kQ8_0;
    case UploadEncoding::kBF16:
      return GgmlType::kBF16;
    case UploadEncoding::kF32:
      return GgmlType::kF32;
    default:
      return stored;
  }
}

enum class ProjectionRows : std::uint8_t { kOther, kHalf, kPacked };
struct MatrixPlacement {
  GgmlType resident;
  ProjectionRows rows;
  bool narrow_in_place{};
};

[[nodiscard]] constexpr MatrixPlacement MatrixPlacementFor(
    GgmlType type, bool narrow_matrix) noexcept {
  switch (type) {
    case GgmlType::kBF16:
      return {narrow_matrix ? GgmlType::kF16 : type, ProjectionRows::kHalf,
              narrow_matrix};
    case GgmlType::kF16:
      return {type, ProjectionRows::kHalf};
    case GgmlType::kQ8_0:
      return {type, ProjectionRows::kPacked};
    default:
      return {type, ProjectionRows::kOther};
  }
}

struct StackPlacement {
  GgmlType upload, resident;
  bool narrow{};
};

[[nodiscard]] constexpr std::optional<StackPlacement> StackPlacementFor(
    GgmlType stored, bool gate) noexcept {
  constexpr auto f32 = GgmlType::kF32, f16 = GgmlType::kF16;
  if (gate) {
    const auto rule = UploadEncodingFor(UploadRole::kSsmGate, stored);
    if (rule == UploadEncoding::kUnsupported)
      return std::nullopt;
    const auto upload = ResidentType(rule, stored);
    return StackPlacement{upload, f16, upload == f32};
  }
  if (stored == f32)
    return StackPlacement{f32, f16, true};
  if (stored == f16 || stored == GgmlType::kQ8_0)
    return StackPlacement{stored, stored};
  return std::nullopt;
}

[[nodiscard]] constexpr bool StackPackedRows(GgmlType stored) noexcept {
  return MatrixPlacementFor(stored, false).rows == ProjectionRows::kPacked;
}

[[nodiscard]] constexpr std::optional<GgmlType> MixerPackedCopyType(
    GgmlType stored, std::uint64_t cols) noexcept {
  const auto rule = UploadEncodingFor(UploadRole::kMixerPackedCopy, stored);
  if (rule == UploadEncoding::kUnsupported)
    return std::nullopt;
  const auto resident = ResidentType(rule, stored);
  const auto block = quant::QuantizedBlockElements(resident);
  if (!block || cols % block != 0)
    return std::nullopt;
  return resident;
}
[[nodiscard]] constexpr bool UploadAccepts(UploadRole role,
                                           core::GgmlType type) noexcept {
  return UploadEncodingFor(role, type) != UploadEncoding::kUnsupported;
}

constexpr GgmlType RequantizedBfloatRows(GgmlType stored,
                                         bool prefer_packed = true) {
  return prefer_packed && UploadEncodingFor(UploadRole::kRequantizeBf16,
                                            stored) == UploadEncoding::kQ8_0
             ? GgmlType::kQ8_0
             : stored;
}
inline constexpr std::string_view kBfloatRequantizationFormats = "Q8_0 or BF16";
inline constexpr std::string_view kBatchedExpertFormats = "Q8_0/NVFP4 or BF16";

}  // namespace gufo::core::weights
