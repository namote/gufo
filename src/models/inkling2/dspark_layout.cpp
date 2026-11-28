#include "src/models/inkling2/dspark_layout.hpp"

namespace gufo::models::inkling2 {
namespace {

bool Fail(std::string* why, std::string message) {
  if (why != nullptr)
    *why = std::move(message);
  return false;
}

}  // namespace

std::optional<DraftMatrixType> ClassifyDraftMatrices(
    const DraftTensorLookup& find, std::string* why) {
  std::optional<core::GgmlType> common;
  for (int l = 0; l < kDraftLayers; ++l) {
    for (const auto& m : kDraftMatrices) {
      const std::string name =
          "blk." + std::to_string(l) + "." + std::string(m.suffix);
      const auto t = find(name);
      if (!t) {
        Fail(why, "missing tensor " + name);
        return std::nullopt;
      }
      if (t->elements != m.elements) {
        Fail(why, "unexpected tensor " + name + " (" +
                      std::to_string(t->elements) + " values, expected " +
                      std::to_string(m.elements) + ")");
        return std::nullopt;
      }
      if (t->type != core::GgmlType::kQ8_0 &&
          t->type != core::GgmlType::kBF16) {
        Fail(why, name + " is " + std::string(core::ToString(t->type)) +
                      ", expected Q8_0 or BF16");
        return std::nullopt;
      }
      if (common && *common != t->type) {
        Fail(why, name + " is " + std::string(core::ToString(t->type)) +
                      ", the other layer matrices " +
                      std::string(core::ToString(*common)));
        return std::nullopt;
      }
      common = t->type;
    }
  }
  return *common == core::GgmlType::kQ8_0 ? DraftMatrixType::kQ8_0
                                          : DraftMatrixType::kBF16;
}

std::optional<DraftMatrixType> ClassifyDraftMatrices(
    const core::GgufReader& reader, std::string* why) {
  return ClassifyDraftMatrices(
      [&](std::string_view name) -> std::optional<DraftTensorMeta> {
        const auto* t = reader.FindTensor(name);
        if (t == nullptr)
          return std::nullopt;
        return DraftTensorMeta{t->type, t->ElementCount()};
      },
      why);
}

bool DraftTargetSupported(core::GgmlType token_embd, core::GgmlType output,
                          std::string* why) {
  const auto ok = [](core::GgmlType t) {
    return t == core::GgmlType::kQ8_0 || t == core::GgmlType::kBF16;
  };
  if (!ok(token_embd))
    return Fail(why, "DSpark needs a Q8_0 or BF16 token embedding, not " +
                         std::string(core::ToString(token_embd)));
  if (!ok(output))
    return Fail(why, "DSpark needs a Q8_0 or BF16 LM head, not " +
                         std::string(core::ToString(output)));
  return true;
}

}  // namespace gufo::models::inkling2
