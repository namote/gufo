#include "src/models/inkling2/dspark_layout.hpp"

#include <algorithm>
#include <thread>

#include "src/core/weights/encoding.hpp"

namespace gufo::models::inkling2 {
namespace {

bool DraftFormat(core::GgmlType type) {
  return core::weights::UploadAccepts(
      core::weights::UploadRole::kRequantizeBf16, type);
}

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
      if (t->columns != m.input_columns || t->rows != m.output_rows) {
        Fail(why, "unexpected tensor " + name + " (expected " +
                      std::to_string(m.output_rows) + " rows of " +
                      std::to_string(m.input_columns) + " values)");
        return std::nullopt;
      }
      if (!DraftFormat(t->type)) {
        Fail(why, name + " is " + std::string(core::ToString(t->type)) +
                      ", expected " +
                      std::string(core::weights::kBfloatRequantizationFormats));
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
  return common;
}

std::optional<DraftMatrixType> ClassifyDraftMatrices(
    const core::GgufReader& reader, std::string* why) {
  return ClassifyDraftMatrices(
      [&](std::string_view name) -> std::optional<DraftTensorMeta> {
        const auto* t = reader.FindTensor(name);
        if (t == nullptr)
          return std::nullopt;
        if (t->dimensions.size() != 2)
          return DraftTensorMeta{t->type};
        return DraftTensorMeta{t->type, t->dimensions[0], t->dimensions[1]};
      },
      why);
}

void QuantizeBf16ToQ8_0(const std::uint16_t* src, std::uint64_t n,
                        std::uint8_t* dst) {
  core::weights::EncodeRowsQ8_0(core::GgmlType::kBF16,
                                reinterpret_cast<const std::uint8_t*>(src), 64,
                                n / 32, 32, dst);
}

void QuantizeBf16ToQ8_0Parallel(const std::uint16_t* src, std::uint64_t n,
                                std::uint8_t* dst) {
  core::weights::EncodeRowsQ8_0Parallel(
      core::GgmlType::kBF16, reinterpret_cast<const std::uint8_t*>(src), 64,
      n / 32, 32, dst,
      std::clamp(std::thread::hardware_concurrency(), 1U, 16U));
}

bool DraftTargetSupported(core::GgmlType token_embd, core::GgmlType output,
                          std::string* why) {
  if (!DraftFormat(token_embd))
    return Fail(why,
                "DSpark needs a " +
                    std::string(core::weights::kBfloatRequantizationFormats) +
                    " token embedding, not " +
                    std::string(core::ToString(token_embd)));
  if (!DraftFormat(output))
    return Fail(why,
                "DSpark needs a " +
                    std::string(core::weights::kBfloatRequantizationFormats) +
                    " LM head, not " + std::string(core::ToString(output)));
  return true;
}

}  // namespace gufo::models::inkling2
