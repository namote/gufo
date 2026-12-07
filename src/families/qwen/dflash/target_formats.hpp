#pragma once

#include <optional>

#include "src/core/weights/kernel_registry.hpp"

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

}  // namespace gufo::models::qwen
