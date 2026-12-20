#pragma once

#include <optional>

#include "src/core/weights/kernel_registry.hpp"
#include "src/core/weights/matrix.hpp"
#include "src/core/weights/tensor_ref.hpp"

namespace gufo::models::qwen {

enum class DraftRows { kEmbedding, kOutput };

constexpr bool SupportsBorrowedDraftRows(std::optional<core::GgmlType> format,
                                         DraftRows role) {
  using T = core::GgmlType;
  using Registry = core::weights::KernelRegistry<DraftRows, const bool*>;
  constexpr bool supported = true;
  constexpr auto any = +[](DraftRows) { return true; };
  constexpr auto output = +[](DraftRows r) { return r == DraftRows::kOutput; };
  const Registry::Entry entries[]{
      {{"draft_target", T::kF32, "borrowed_rows"}, any, &supported},
      {{"draft_target", T::kBF16, "borrowed_rows"}, any, &supported},
      {{"draft_target", T::kQ8_0, "borrowed_rows"}, any, &supported},
      {{"draft_target", T::kQ6_K, "borrowed_head"}, output, &supported}};
  return format && Registry(entries).Resolve("draft_target", *format, role);
}

/// Embedding lookup gathers individual rows. The projection can also use
/// one complete EXL3 matrix, whose descriptor belongs to the target.
inline core::weights::TensorRef BorrowDraftTensor(
    const core::weights::DeviceTensor& tensor, DraftRows role) {
  if (tensor.empty() || tensor.experts != 1)
    return {};
  if (tensor.has_descriptor()) {
    if (role != DraftRows::kOutput || !tensor.is_full_descriptor())
      return {};
  } else if (!SupportsBorrowedDraftRows(tensor.row_format(), role)) {
    return {};
  }
  return {.data = tensor.data,
          .type = tensor.type,
          .num_elements = std::size_t{tensor.rows} * tensor.cols,
          .exl3 = tensor.exl3};
}

}  // namespace gufo::models::qwen
