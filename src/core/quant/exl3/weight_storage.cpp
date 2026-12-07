#include "src/core/quant/exl3/weight_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "src/core/mapped_safetensors.hpp"
#include "src/core/quant/exl3/coverage.hpp"
#include "src/core/quant/exl3/format.hpp"
#include "src/core/quant/host_convert.hpp"

namespace gufo::quant::exl3 {
using core::weights::Exl3HostLinear;
using core::weights::Matrix;
namespace {
[[noreturn]] void Fail(const std::string& message) {
  throw std::runtime_error("native checkpoint weights: " + message);
}
std::size_t Destination(std::span<const std::size_t> permutation,
                        std::size_t index) {
  return permutation.empty() ? index : permutation[index];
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

OwnedLinear CopyPermutedLinear(const Linear& lin,
                               std::span<const std::size_t> in_dest,
                               std::span<const std::size_t> out_dest) {
  const std::size_t k = lin.in_features, n = lin.out_features;
  const std::size_t words = static_cast<std::size_t>(lin.rate.TileWords());
  const std::size_t tiles_k = k / 16, tiles_n = n / 16;
  OwnedLinear h;
  h.trellis.resize(tiles_k * tiles_n * words);
  h.suh.resize(k);
  h.svh.resize(n);
  std::vector<std::size_t> row_tile(tiles_k), col_tile(tiles_n);
  for (std::size_t t = 0; t < tiles_k; ++t)
    row_tile[t] = Destination(in_dest, t * 16) / 16;
  for (std::size_t t = 0; t < tiles_n; ++t)
    col_tile[t] = Destination(out_dest, t * 16) / 16;
  for (std::size_t tk = 0; tk < tiles_k; ++tk) {
    for (std::size_t tn = 0; tn < tiles_n; ++tn) {
      std::memcpy(
          h.trellis.data() + (row_tile[tk] * tiles_n + col_tile[tn]) * words,
          lin.trellis + (tk * tiles_n + tn) * words, words * 2);
    }
  }
  for (std::size_t i = 0; i < k; ++i)
    h.suh[Destination(in_dest, i)] = lin.suh[i];
  for (std::size_t j = 0; j < n; ++j)
    h.svh[Destination(out_dest, j)] = lin.svh[j];
  h.view.trellis = h.trellis.data();
  h.view.suh = h.suh.data();
  h.view.svh = h.svh.data();
  h.view.k = static_cast<std::uint32_t>(k);
  h.view.n = static_cast<std::uint32_t>(n);
  h.view.rate = lin.rate;
  h.view.codebook = lin.codebook;
  return h;
}

// Effective BF16 weight of an EXL3 linear, written [out][in] with reorders.
void MaterializeLinearBf16(const Linear& lin, std::uint16_t* out, int threads,
                           std::span<const std::size_t> in_dest,
                           std::span<const std::size_t> out_dest) {
  const std::size_t k = lin.in_features;
  const std::size_t n = lin.out_features;
  constexpr std::size_t kChunk = 512;  // columns per work item (x 128)
  const std::size_t chunks = (n + kChunk - 1) / kChunk;
  std::vector<double> suh(k), svh(n);
  for (std::size_t i = 0; i < k; ++i)
    suh[i] = HalfToDouble(lin.suh[i]);
  for (std::size_t j = 0; j < n; ++j)
    svh[j] = HalfToDouble(lin.svh[j]);

  std::atomic<std::size_t> next{0};
  auto work = [&] {
    std::vector<std::uint16_t> inner;
    std::vector<double> block;
    std::vector<double> column(k);
    for (std::size_t c = next++; c < chunks; c = next++) {
      const std::size_t n0 = c * kChunk;
      const std::size_t w = std::min(kChunk, n - n0);
      inner.resize(k * w);
      DequantInnerColumns(lin.trellis, k, n, lin.rate, lin.codebook, n0, w,
                          inner.data());
      block.assign(k * w, 0.0);
      for (std::size_t i = 0; i < k * w; ++i)
        block[i] = HalfToDouble(inner[i]);
      // H_k along each column, then scale rows by suh.
      for (std::size_t j = 0; j < w; ++j) {
        for (std::size_t i = 0; i < k; ++i)
          column[i] = block[i * w + j];
        HadamardBlocks(std::span<double>(column));
        for (std::size_t i = 0; i < k; ++i)
          block[i * w + j] = column[i] * suh[i];
      }
      // H_n within each 128-column block of every row, then scale by svh.
      for (std::size_t i = 0; i < k; ++i) {
        std::span<double> row(block.data() + i * w, w);
        HadamardBlocks(row);
        for (std::size_t j = 0; j < w; ++j) {
          out[Destination(out_dest, n0 + j) * k + Destination(in_dest, i)] =
              quant::FloatToBf16RneQuietNan(
                  static_cast<float>(row[j] * svh[n0 + j]));
        }
      }
    }
  };
  const int count = std::max(1, threads);
  std::vector<std::thread> pool;
  for (int t = 1; t < count; ++t)
    pool.emplace_back(work);
  work();
  for (auto& t : pool)
    t.join();
}

void EffectiveBf16(const DeviceLinear& linear, std::uint16_t* out,
                   int threads) {
  Linear lin;
  lin.in_features = linear.k;
  lin.out_features = linear.n;
  lin.rate = linear.rate;
  lin.codebook = linear.codebook;
  lin.trellis = linear.trellis;
  lin.suh = linear.suh;
  lin.svh = linear.svh;
  MaterializeLinearBf16(lin, out, threads);
}

}  // namespace gufo::quant::exl3
