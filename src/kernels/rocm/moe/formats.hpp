#pragma once

#include <optional>

#include "src/core/weights/encoding.hpp"
#include "src/core/weights/kernel_registry.hpp"
#include "src/core/weights/matrix.hpp"

namespace gufo::hip::moe {

using BankFormat = std::optional<core::GgmlType>;
struct BankLayout {
  BankFormat format;  // Resident descriptor when empty.
  unsigned rows, cols, experts;
  bool present;
};

inline BankLayout DescribeBank(const core::weights::DeviceTensor& w) {
  return {w.row_format(), w.rows, w.cols, w.experts, !w.empty()};
}

enum class FormatRole {
  kHalfRouter,
  kShared,
  kSharedHalf,
  kSharedTiled,
  kRouted,
  kTiledPair,
  kPackedPair,
  kGatedPair,
  kDescriptor,
  kInject
};

struct FormatShape {
  FormatRole role;
  BankLayout bank;
  unsigned used;
};

using FormatRegistry =
    core::weights::KernelRegistry<FormatShape, const FormatRole*, BankFormat>;

inline constexpr FormatRole kHalfRouter = FormatRole::kHalfRouter,
                            kShared = FormatRole::kShared,
                            kSharedHalf = FormatRole::kSharedHalf,
                            kSharedTiled = FormatRole::kSharedTiled,
                            kRouted = FormatRole::kRouted,
                            kTiledPair = FormatRole::kTiledPair,
                            kPackedPair = FormatRole::kPackedPair,
                            kGatedPair = FormatRole::kGatedPair,
                            kDescriptor = FormatRole::kDescriptor,
                            kInject = FormatRole::kInject;

template<FormatRole Role>
constexpr bool AcceptFormat(FormatShape shape) {
  if (shape.role != Role)
    return false;
  if constexpr (Role == FormatRole::kSharedTiled)
    return shape.bank.cols % 32 == 0;
  if constexpr (Role == FormatRole::kGatedPair)
    return shape.used <= 32;
  // Whole K-quant superblocks per row (ProjectIndexed rejects a partial one).
  if constexpr (Role == FormatRole::kPackedPair)
    return shape.bank.cols % 256 == 0;
  return true;
}

using Ggml = core::GgmlType;
inline constexpr FormatRegistry::Entry kMoeFormatEntries[]{
    {{"moe", Ggml::kF16, "half_router"},
     AcceptFormat<kHalfRouter>,
     &kHalfRouter},
    {{"moe", Ggml::kQ8_0, "shared"}, AcceptFormat<kShared>, &kShared},
    {{"moe", Ggml::kQ8_0, "shared_half"},
     AcceptFormat<kSharedHalf>,
     &kSharedHalf},
    {{"moe", Ggml::kQ8_0, "shared_tiled"},
     AcceptFormat<kSharedTiled>,
     &kSharedTiled},
    {{"moe", Ggml::kQ8_0, "routed_final"}, AcceptFormat<kRouted>, &kRouted},
    {{"moe", Ggml::kQ4_K, "tiled_pair"}, AcceptFormat<kTiledPair>, &kTiledPair},
    // Expert-sorted gate/up over packed Q8_1 rows, one weight read shared by
    // the tokens of an expert group: the formats with a multi-token paired
    // packed dot (ggml PackedRows::Dots<2>, affine K-quants); a static_assert
    // in ggml/projection.hip keeps this list equal to PackedRows::kAffine.
    {{"moe", Ggml::kQ4_K, "packed_pair"},
     AcceptFormat<kPackedPair>,
     &kPackedPair},
    {{"moe", Ggml::kQ5_K, "packed_pair"},
     AcceptFormat<kPackedPair>,
     &kPackedPair},
    {{"moe", Ggml::kQ4_K, "gated_pair"}, AcceptFormat<kGatedPair>, &kGatedPair},
    {{"moe", Ggml::kQ5_K, "gated_pair"}, AcceptFormat<kGatedPair>, &kGatedPair},
    {{"moe", Ggml::kQ8_0, "gated_pair"}, AcceptFormat<kGatedPair>, &kGatedPair},
    {{"moe", {}, "descriptor"}, AcceptFormat<kDescriptor>, &kDescriptor},
    {{"moe", Ggml::kF32, "combine_inject"}, AcceptFormat<kInject>, &kInject}};
inline constexpr FormatRegistry kMoeFormats(kMoeFormatEntries);

constexpr bool Supports(FormatRole role, BankLayout bank, unsigned used = 0,
                        const FormatRegistry& registry = kMoeFormats) {
  return bank.present &&
         registry.Resolve("moe", bank.format, {role, bank, used});
}

constexpr bool PairedBank(BankLayout a, BankLayout b) {
  return a.format == b.format && a.rows == b.rows && a.cols == b.cols &&
         a.experts == b.experts;
}

}  // namespace gufo::hip::moe
