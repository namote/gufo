#include "src/core/quant/exl3/packed_sidecar.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/weights/kernel_registry.hpp"

namespace gufo::quant::exl3 {
namespace {
[[noreturn]] void Fail(const std::string& message) {
  throw std::runtime_error(message);
}
std::string ReadManifest(const std::filesystem::path& path) {
  if (!std::filesystem::is_regular_file(path) ||
      std::filesystem::file_size(path) > 1024 * 1024)
    Fail("missing or oversized manifest");
  std::ifstream in(path, std::ios::binary);
  if (!in)
    Fail("cannot read manifest");
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
using MatrixCheck = void (*)(const Tensor&, const std::string&);
void CheckQ8(const Tensor& tensor, const std::string& name) {
  for (std::size_t offset = 0; offset < tensor.bytes;
       offset += sizeof(block_q8_0)) {
    std::uint16_t bits;
    std::memcpy(&bits, tensor.data + offset, 2);
    const auto scale = HalfToDouble(bits);
    if (!std::isfinite(scale) || scale < 0)
      Fail("invalid Q8 scale " + name);
    for (std::size_t i = 2; i < sizeof(block_q8_0); ++i)
      if (tensor.data[offset + i] == 128)
        Fail("invalid Q8 code " + name);
  }
}

using PackedLayout =
    core::weights::KernelRegistry<const SidecarMatrix&, MatrixCheck>;
constexpr PackedLayout::Entry kPackedLayouts[]{
    {{"hc_mix", core::GgmlType::kQ8_0, "sidecar_blocks"},
     [](const SidecarMatrix& m) {
       return m.rows && m.cols &&
              m.cols % QuantizedBlockElements(core::GgmlType::kQ8_0) == 0;
     },
     CheckQ8}};
constexpr PackedLayout kPackedRegistry(kPackedLayouts);
}  // namespace

std::shared_ptr<Checkpoint> OpenPackedSidecar(
    const std::filesystem::path& model, std::string_view stem,
    std::string_view schema, const Checkpoint* checkpoint,
    std::span<const SidecarMatrix> matrices, core::GgmlType format,
    std::string_view label) try {
  const auto directory = model / stem;
  const auto receipt = model / (std::string(stem) + ".json");
  if (!std::filesystem::exists(directory) &&
      !std::filesystem::is_symlink(directory) &&
      !std::filesystem::exists(receipt) &&
      !std::filesystem::is_symlink(receipt))
    return {};
  if (!std::filesystem::is_directory(directory) || !checkpoint)
    Fail("invalid sidecar directory/checkpoint");
  const auto manifest = json::parse(ReadManifest(receipt));
  if (manifest.member_str("schema") != schema ||
      manifest.member_str("model_index_sha256") !=
          crypto::Sha256FileHex(model / "model.safetensors.index.json"))
    Fail("manifest schema/model identity mismatch");
  const auto* entries = manifest.find("tensors");
  if (!entries || !entries->is_object() ||
      entries->members().size() != matrices.size())
    Fail("incomplete tensor manifest");
  auto packed = std::make_shared<Checkpoint>(Checkpoint::Open(directory));
  if (packed->tensors().size() != matrices.size())
    Fail("sidecar tensor count mismatch");
  const auto block = QuantizedBlockElements(format);
  const auto block_bytes = QuantizedRowBytes(format, block);
  for (const auto& matrix : matrices) {
    const auto& [name, rows, cols] = matrix;
    const auto check = kPackedRegistry.Resolve("hc_mix", format, matrix);
    const auto* original = checkpoint->Find(name);
    const auto* tensor = packed->Find(name);
    const auto* entry = entries->find(name);
    if (!check || !original || original->dtype != DType::kF16 ||
        original->shape != std::vector<std::int64_t>{rows, cols} || !tensor ||
        !entry || !entry->is_object() || tensor->dtype != DType::kU8 ||
        tensor->shape !=
            std::vector<std::int64_t>{rows,
                                      static_cast<std::int64_t>(cols / block),
                                      static_cast<std::int64_t>(block_bytes)} ||
        tensor->bytes != std::size_t{rows} * (cols / block) * block_bytes)
      Fail("invalid tensor shape/dtype " + name);
    if (entry->member_str("target_weight_sha256") !=
            crypto::Sha256Hex({original->data, original->bytes}) ||
        entry->member_str("packed_weight_sha256") !=
            crypto::Sha256Hex({tensor->data, tensor->bytes}))
      Fail("tensor identity mismatch " + name);
    check(*tensor, name);
  }
  return packed;
} catch (const std::exception& error) {
  throw std::runtime_error(std::string(label) + ": " + error.what());
}
}  // namespace gufo::quant::exl3
