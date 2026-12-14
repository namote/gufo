#pragma once

#include <optional>

#include "src/core/weights/kernel_registry.hpp"
#include "src/core/weights/tensor_ref.hpp"
#include "src/families/decoder/blocks.hpp"

namespace gufo::families::decoder {

enum class DenseWeight { kQ6Head, kExl3, kQ8, kFloat, kHalf, kBfloat };
struct DenseGeometry {
  DenseWeight weight;
  bool stable{}, half_gemm{};
  bool library{};
  auto operator<=>(const DenseGeometry&) const = default;
};
enum DenseKey : unsigned {
  DenseMatrix = 1,
  DensePrefill = 2,
  DenseBatch = 4,
  DenseSide = 8,
  DenseHalf = 16,
  DenseTiled = 32,
  DenseQ8 = 64,
  DenseWideHead = 128
};
enum class DenseFamily {
  kHead,
  kExl3,
  kExl3Prefill,
  kStable,
  kPlainPrefill,
  kSmall,
  kSgemm,
  kHgemm,
  kBgemm,
  kVec,
  kHalfGemm,
  kTiledGemm,
  kTiledHead
};
enum class DenseConvert { kNone, kRows, kBatchRows, kHalf, kBfloat, kTiled };
enum class DensePieces { kPass, kScratch, kHead };
struct DenseLayout {
  DenseFamily family;
  DenseConvert convert{};
  DensePieces pieces{};
  auto operator<=>(const DenseLayout&) const = default;
};
constexpr DenseLayout SelectDense(const DenseGeometry& g, unsigned key) {
  using W = DenseWeight;
  using F = DenseFamily;
  using C = DenseConvert;
  const bool mat = key & DenseMatrix, prefill = key & DensePrefill;
  if (g.weight == W::kQ6Head && (key & DenseWideHead))
    return {.family = F::kTiledHead,
            .convert = key & DenseTiled ? C::kNone : C::kTiled,
            .pieces =
                key & DenseTiled ? DensePieces::kPass : DensePieces::kScratch};
  if (g.weight == W::kQ6Head)
    return {.family = F::kHead,
            .convert = key & DenseQ8 ? C::kNone : C::kRows,
            .pieces = DensePieces::kHead};
  if (g.weight == W::kExl3)
    return {.family = prefill ? F::kExl3Prefill : F::kExl3,
            .pieces = prefill ? DensePieces::kPass : DensePieces::kScratch};
  if (prefill && ((g.weight != W::kQ8 && g.stable) ||
                  (g.weight == W::kHalf && g.half_gemm)))
    return {F::kPlainPrefill, key & DenseHalf ? C::kNone : C::kHalf,
            DensePieces::kScratch};
  if (g.weight != W::kQ8 && g.stable)
    return {F::kStable};
  if (key & DenseBatch) {
    if (g.weight != W::kQ8)
      return {F::kSmall};
    return {F::kVec, key & DenseQ8 ? C::kNone : C::kBatchRows};
  }
  if (g.weight == W::kQ8) {
    if ((key & DenseQ8) || !mat)
      return {F::kVec, key & DenseQ8 ? C::kNone : C::kRows};
    if (g.half_gemm && (!(key & DenseSide) || key & DenseHalf))
      return {.family = F::kHalfGemm,
              .convert = key & DenseHalf ? C::kNone : C::kHalf,
              .pieces = DensePieces::kScratch};
    return {.family = F::kTiledGemm,
            .convert = key & DenseTiled ? C::kNone : C::kTiled,
            .pieces = DensePieces::kScratch};
  }
  if (!mat)
    return {F::kSmall};
  if (g.weight == W::kFloat)
    return {F::kSgemm};
  if (g.weight == W::kBfloat)
    return {.family = F::kBgemm,
            .convert = C::kBfloat,
            .pieces = DensePieces::kScratch};
  return {.family = F::kHgemm,
          .convert = key & DenseHalf ? C::kNone : C::kHalf,
          .pieces = DensePieces::kScratch};
}

/// Whether a vector batch of rows (no DenseMatrix, DensePrefill or
/// DenseWideHead key) computes each row to the bits of its one-row pass:
/// every such route of a 16-bit weight runs the small row GEMM (kSmall or
/// kStable: LaunchRows, each row's sum in the one-row order), which
/// projection_ops_test pins bitwise. Callers may then project several
/// sessions' rows at once.
constexpr bool DenseVectorRowsIndependent(const DenseGeometry& g) {
  if (g.weight != DenseWeight::kHalf && g.weight != DenseWeight::kBfloat)
    return false;
  for (unsigned key = 0; key < DenseWideHead; ++key) {
    if (key & (DenseMatrix | DensePrefill))
      continue;
    const auto family = SelectDense(g, key).family;
    if (family != DenseFamily::kSmall && family != DenseFamily::kStable)
      return false;
  }
  return true;
}

// Dense programs are selected from the resident format, after any upload
// conversion. The native-head role never binds the ordinary dense fallback.
using DenseRegistry =
    core::weights::KernelRegistry<std::pair<unsigned, unsigned>,
                                  const DenseWeight*,
                                  std::optional<core::GgmlType>>;
namespace detail {
template<DenseWeight Weight>
inline constexpr auto kDenseWeight = Weight;
constexpr bool NonemptyProjection(std::pair<unsigned, unsigned> shape) {
  return shape.first && shape.second;
}
inline constexpr DenseRegistry::Entry kDenseKernels[]{
    {{"dense", std::nullopt, "descriptor bank"},
     NonemptyProjection,
     &kDenseWeight<DenseWeight::kExl3>},
    {{"dense", core::GgmlType::kF32, "nonempty"},
     NonemptyProjection,
     &kDenseWeight<DenseWeight::kFloat>},
    {{"dense", core::GgmlType::kF16, "nonempty"},
     NonemptyProjection,
     &kDenseWeight<DenseWeight::kHalf>},
    {{"dense", core::GgmlType::kBF16, "nonempty"},
     NonemptyProjection,
     &kDenseWeight<DenseWeight::kBfloat>},
    {{"dense", core::GgmlType::kQ8_0, "blocks"},
     [](auto s) { return s.first && s.second && s.second % 32 == 0; },
     &kDenseWeight<DenseWeight::kQ8>},
    {{"native_head", core::GgmlType::kQ6_K, "blocks"},
     [](auto s) { return s.first && s.second && s.second % 256 == 0; },
     &kDenseWeight<DenseWeight::kQ6Head>},
};
}  // namespace detail
inline constexpr DenseRegistry kDenseRegistry(detail::kDenseKernels);

struct ResidentProjectionRows {
  bool packed{}, widened{};
};
constexpr ResidentProjectionRows BindResidentProjection(core::GgmlType format,
                                                        unsigned out,
                                                        unsigned in) {
  const auto* weight = kDenseRegistry.Resolve("dense", format, {out, in});
  return {weight && *weight == DenseWeight::kQ8,
          weight && *weight == DenseWeight::kBfloat};
}

inline const DenseWeight* ResolveDenseWeight(
    const core::weights::TensorRef& tensor, unsigned out, unsigned in) {
  const auto format = tensor.exl3 ? std::nullopt : std::optional{tensor.type};
  return kDenseRegistry.Resolve("dense", format, {out, in});
}
inline bool HasDescriptorProjection(const core::weights::TensorRef& tensor,
                                    unsigned out, unsigned in) {
  const auto* selected = ResolveDenseWeight(tensor, out, in);
  return selected && *selected == DenseWeight::kExl3;
}

struct DenseActivations {
  bool packed_rows{}, tiled_rows{};
};

// Resolve the consumer before binding its producers. These are the
// layouts its ordinary vector and matrix programs would otherwise write.
constexpr DenseActivations DenseActivationStorage(
    std::optional<core::GgmlType> format, unsigned rows, unsigned cols) {
  const auto* weight = kDenseRegistry.Resolve("dense", format, {rows, cols});
  if (!weight)
    return {};
  const DenseGeometry geometry{*weight};
  return {SelectDense(geometry, 0).convert == DenseConvert::kRows,
          SelectDense(geometry, DenseMatrix).convert == DenseConvert::kTiled};
}

inline auto BuildDensePlan(DenseLayout layout,
                           const core::plan::KernelTable& kernels) {
  using namespace core::plan;
  using C = DenseConvert;
  using F = DenseFamily;
  constexpr std::string_view names[]{
      "head_q6",   "exl3",       "exl3_prefill", "stable", "plain_prefill",
      "small",     "sgemm",      "hgemm",        "bgemm",  "vec",
      "half_gemm", "tiled_gemm", "head_q6_tiled"};
  const Buffer x{"x"}, weight{"weight", 0, Format::kBytes}, y{"out"};
  Buffer input = x;
  switch (layout.family) {
    case F::kPlainPrefill:
    case F::kHgemm:
    case F::kHalfGemm:
      input = {"x.half", 0, Format::kF16};
      break;
    case F::kBgemm:
      input = {"x.bfloat", 0, Format::kBF16};
      break;
    case F::kHead:
    case F::kVec:
      input = {"x.q8_rows", 0, Format::kQ8};
      break;
    case F::kTiledHead:
    case F::kTiledGemm:
      input = {"x.q8_tiled", 0, Format::kQ8};
      break;
    default:
      break;
  }
  LaunchList list{{weight}, {y}, {}};
  if (layout.convert != C::kNone) {
    constexpr std::string_view conversions[]{"",     "pack_rows", "pack_batch",
                                             "half", "bfloat",    "tile"};
    list.inputs.push_back(x);
    list.launches.push_back({conversions[static_cast<unsigned>(layout.convert)],
                             Shape::PassRows(),
                             {x},
                             {input}});
  } else
    list.inputs.push_back(input);
  AppendProjection(list, {names[static_cast<unsigned>(layout.family)],
                          Shape::PassRows(),
                          {weight, input},
                          {y}});
  return BuildPlan(std::move(list), kernels);
}

class DensePlans : public core::plan::PlanCache<DenseLayout> {
public:
  DensePlans(DenseGeometry g, const core::plan::KernelTable& kernels)
      : PlanCache(
            (g.weight == DenseWeight::kQ6Head ? DenseWideHead : DenseQ8) * 2 -
                1,
            [&](unsigned key) { return SelectDense(g, key); },
            [&](DenseLayout l) { return BuildDensePlan(l, kernels); }) {}
};

}  // namespace gufo::families::decoder
