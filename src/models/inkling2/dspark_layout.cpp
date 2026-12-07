#include "src/models/inkling2/dspark_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <system_error>
#include <thread>
#include <vector>

#include "src/core/quant/host_convert.hpp"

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
      if (t->columns != m.input_columns || t->rows != m.output_rows) {
        Fail(why, "unexpected tensor " + name + " (expected " +
                      std::to_string(m.output_rows) + " rows of " +
                      std::to_string(m.input_columns) + " values)");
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
        if (t->dimensions.size() != 2)
          return DraftTensorMeta{t->type};
        return DraftTensorMeta{t->type, t->dimensions[0], t->dimensions[1]};
      },
      why);
}

void QuantizeBf16ToQ8_0(const std::uint16_t* src, std::uint64_t n,
                        std::uint8_t* dst) {
  for (std::uint64_t b = 0; b < n / 32; ++b) {
    float x[32];
    for (int j = 0; j < 32; ++j)
      x[j] = quant::Bf16ToFloat(src[b * 32 + j]);
    quant::EncodeQ8_0BlockRef(x, dst + b * 34);
  }
}

void QuantizeBf16ToQ8_0Parallel(const std::uint16_t* src, std::uint64_t n,
                                std::uint8_t* dst) {
  const std::uint64_t blocks = n / 32;
  const unsigned nt = static_cast<unsigned>(std::clamp<std::uint64_t>(
      std::min<std::uint64_t>(std::thread::hardware_concurrency(), blocks), 1,
      16));
  const auto slice = [&](unsigned i) {
    const std::uint64_t b0 = blocks * i / nt, b1 = blocks * (i + 1) / nt;
    QuantizeBf16ToQ8_0(src + b0 * 32, (b1 - b0) * 32, dst + b0 * 34);
  };
  std::vector<std::thread> pool;
  pool.reserve(nt);
  unsigned started = 0;
  try {
    for (; started + 1 < nt; ++started)
      pool.emplace_back(slice, started);
  } catch (const std::system_error&) {
    // no more threads: this one quantizes the slices not started
  }
  for (unsigned i = started; i < nt; ++i)
    slice(i);
  for (auto& th : pool)
    th.join();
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
