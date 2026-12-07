#include "src/core/quant/exl3/weight_storage.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "src/core/mapped_safetensors.hpp"
#include "src/core/quant/exl3/coverage.hpp"

namespace gufo::quant::exl3 {
using core::weights::Exl3HostLinear;
using core::weights::Matrix;
namespace {
[[noreturn]] void Fail(const std::string& message) {
  throw std::runtime_error("native checkpoint weights: " + message);
}
}  // namespace

PlainWeight BindPlainWeight(WeightStorage& storage, const std::string& name,
                            unsigned cols, unsigned rows) {
  const auto* tensor = storage.checkpoint->Find(name);
  const bool owned = !tensor && storage.supplementary.contains(name);
  if (owned)
    tensor = &storage.supplementary.at(name);
  if (!tensor || tensor->Elements() != std::int64_t{cols} * rows ||
      tensor->shape.empty() ||
      (rows > 1 && (tensor->shape[0] != rows ||
                    (cols > 1 && tensor->shape.back() != cols))) ||
      !tensor->FloatType())
    Fail("invalid unquantized operand " + name);
  storage.names.push_back(name);
  Matrix ref;
  ref.data = tensor->data;
  ref.cols = cols;
  ref.rows = rows;
  ref.type = *tensor->FloatType();
  ref.shard = tensor->shard;
  ref.file_offset = tensor->file_offset;
  ref.name = storage.names.back();
  ref.safetensors = !owned;
  ref.memory_owned = owned;
  return {ref, tensor};
}

Matrix BindExl3LinearBank(WeightStorage& storage, const std::string& module,
                          std::uint32_t k, std::uint32_t n,
                          std::uint32_t experts) {
  if (experts == 0 || (experts > 1 && module.find("{}") == std::string::npos))
    Fail("invalid expert bank " + module);
  // Commit storage only after the entire bank has validated.
  std::vector<Exl3HostLinear> bank;
  bank.reserve(experts);
  for (std::uint32_t e = 0; e < experts; ++e) {
    auto name = module;
    if (name.find("{}") != std::string::npos)
      name.replace(name.find("{}"), 2, std::to_string(e));
    const auto lin = storage.checkpoint->GetLinear(name, k, n, false);
    if (!bank.empty() && (lin.rate != bank.front().view.rate ||
                          lin.codebook != bank.front().view.codebook))
      Fail("mixed expert formats in bank " + module + " at " + name);
    const auto* trellis = storage.checkpoint->Find(name + ".trellis");
    const auto* suh = storage.checkpoint->Find(name + ".suh");
    const auto* svh = storage.checkpoint->Find(name + ".svh");
    if (suh->shard != trellis->shard || svh->shard != trellis->shard)
      Fail("projection quartet spans shards: " + name);
    Exl3HostLinear host;
    host.view = {lin.trellis, lin.suh, lin.svh, k, n, lin.rate, lin.codebook};
    host.shard = trellis->shard;
    host.trellis_offset = trellis->file_offset;
    host.suh_offset = suh->file_offset;
    host.svh_offset = svh->file_offset;
    bank.push_back(std::move(host));
  }
  storage.linears.push_back(std::move(bank));
  storage.names.push_back(module);
  Matrix ref;
  ref.data = storage.linears.back().front().view.trellis;
  ref.cols = k;
  ref.rows = n;
  ref.experts = experts;
  ref.name = storage.names.back();
  ref.exl3 = storage.linears.back();
  return ref;
}

void BindSupplementaryWeights(WeightStorage& storage,
                              const std::filesystem::path& patch,
                              const WeightShapes& shapes,
                              std::string_view role) {
  const std::string name_of_role(role);
  if (!patch.empty()) {
    const auto file = core::MappedSafetensors::Open(
        patch, platform::MapHint::kNone, 64U << 20);
    const auto& reader = file.reader;
    for (const auto& [name, entry] : reader.header.members()) {
      if (name == "__metadata__")
        continue;
      const auto expected = shapes.find(name);
      if (expected == shapes.end())
        Fail("unexpected tensor in " + name_of_role + " patch " + name);
      Tensor tensor;
      const auto layout = core::SafetensorsReader::Decode(
          entry, [](const auto& number) { return number.as_size(SIZE_MAX); });
      if (!layout)
        Fail("invalid " + name_of_role + " patch tensor " + name);
      tensor.dtype_name = layout->dtype;
      const unsigned element = tensor.dtype_name == "F32" ? 4 : 2;
      tensor.dtype = tensor.dtype_name == "F16"    ? DType::kF16
                     : tensor.dtype_name == "BF16" ? DType::kBF16
                     : tensor.dtype_name == "F32"  ? DType::kF32
                                                   : DType::kOther;
      if (tensor.dtype == DType::kOther ||
          layout->shape.size() != expected->second.size())
        Fail("invalid " + name_of_role + " patch tensor " + name);
      if (!std::equal(layout->shape.begin(), layout->shape.end(),
                      expected->second.begin()))
        Fail(name_of_role + " patch geometry mismatch " + name);
      tensor.shape = expected->second;
      if (layout->begin == SIZE_MAX || layout->end == SIZE_MAX)
        Fail("invalid " + name_of_role + " patch offset " + name);
      if (!layout->InBounds(reader.payload_size) ||
          !layout->MatchesBytes(element))
        Fail(name_of_role + " patch payload mismatch " + name);
      tensor.bytes = layout->end - layout->begin;
      const auto* bytes =
          reinterpret_cast<const std::uint8_t*>(file.Payload()) + layout->begin;
      if (const auto* existing = storage.checkpoint->Find(name)) {
        if (existing->dtype != tensor.dtype ||
            existing->shape != tensor.shape ||
            existing->bytes != tensor.bytes ||
            std::memcmp(existing->data, bytes, tensor.bytes) != 0)
          Fail("in-shard " + name_of_role + " differs from patch " + name);
      } else {
        storage.converted.emplace_back(bytes, bytes + tensor.bytes);
        tensor.data = storage.converted.back().data();
        storage.supplementary.insert_or_assign(name, std::move(tensor));
      }
    }
  }
  for (const auto& [name, shape] : shapes) {
    const auto* tensor = storage.checkpoint->Find(name);
    if (tensor == nullptr && storage.supplementary.contains(name))
      tensor = &storage.supplementary.at(name);
    if (tensor == nullptr || tensor->shape != shape || !tensor->FloatType())
      Fail("missing/invalid " + name_of_role + " operand " + name);
  }
}

void LogWeightCoverage(std::string_view model, const WeightStorage& storage) {
  std::vector<const DeviceLinear*> views;
  for (const auto& bank : storage.linears)
    for (const auto& host : bank)
      views.push_back(&host.view);
  LogReferencePath(model, views);
}

void Exl3MatVec(const Exl3HostLinear& host, std::span<const float> x,
                std::span<float> y, bool decode_storage) {
  GemvReference(host.view, host.input_blocks, host.output_blocks, x, y,
                decode_storage);
}

}  // namespace gufo::quant::exl3
