#pragma once

#include <cstring>
#include <deque>
#include <span>

#include "src/core/quant/exl3/checkpoint.hpp"
#include "src/core/weights/matrix.hpp"

namespace gufo::quant::exl3 {
struct WeightStorage {
  std::shared_ptr<Checkpoint> checkpoint;
  std::deque<std::vector<core::weights::Exl3HostLinear>> linears;
  std::deque<std::vector<std::uint8_t>> converted;
  std::deque<std::string> names;
  /// Operands supplied separately from the checkpoint; bytes live in converted.
  std::map<std::string, Tensor, std::less<>> supplementary;
};

using WeightShapes = std::map<std::string, std::vector<std::int64_t>>;

core::weights::Matrix BindExl3LinearBank(WeightStorage& storage,
                                         const std::string& module, unsigned k,
                                         unsigned n, unsigned experts = 1);
struct PlainWeight {
  core::weights::Matrix view;
  const Tensor* tensor;
};

PlainWeight BindPlainWeight(WeightStorage& storage, const std::string& name,
                            unsigned cols, unsigned rows);

template<class Row, class Transform>
void ConvertPlainWeight(WeightStorage& storage, PlainWeight& operand, Row row,
                        Transform transform) {
  auto& ref = operand.view;
  const auto cols = ref.cols;
  storage.converted.emplace_back(cols * ref.rows * sizeof(float));
  auto* out = storage.converted.back().data();
  for (unsigned r = 0; r < ref.rows; ++r) {
    const auto dest = row(r);
    for (unsigned col = 0; col < cols; ++col) {
      const float value = transform(operand.tensor->Value(r * cols + col));
      std::memcpy(out + (dest * cols + col) * sizeof(value), &value,
                  sizeof(value));
    }
  }
  ref.data = out;
  ref.type = core::GgmlType::kF32;
  ref.memory_owned = true;
}

void BindSupplementaryWeights(WeightStorage& storage,
                              const std::filesystem::path& path,
                              const WeightShapes& shapes,
                              std::string_view role);
void LogWeightCoverage(std::string_view model, const WeightStorage& storage);
void Exl3MatVec(const core::weights::Exl3HostLinear& host,
                std::span<const float> x, std::span<float> y,
                bool decode_storage = false);

}  // namespace gufo::quant::exl3
