#include "src/families/qwen/draft_artifact.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/matrix_upload.hpp"
#include "src/core/mapped_prefetch.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/host_convert.hpp"
#include "src/models/qwen/dflash_weight_map.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/mtp/detail/allocation.hpp"

namespace gufo::hip {
namespace {

/// Builds the draft-private Q8_0 LM head. Halves the largest read in the draft
/// graph; cannot affect an emitted token because the verifier keeps the BF16
/// head.
[[nodiscard]] models::QwenTensorRef QuantizeDraftHead(
    const models::QwenTensorRef& source, std::vector<void*>& allocations,
    std::size_t& packed_bytes) {
  const std::size_t block_elements =
      quant::QuantizedBlockElements(core::GgmlType::kQ8_0);
  const std::size_t blocks = source.num_elements / block_elements;
  const std::size_t total_bytes =
      blocks * quant::QuantizedRowBytes(core::GgmlType::kQ8_0, block_elements);
  void* device = detail::AllocateDevice(total_bytes);
  allocations.push_back(device);
  kernels::LaunchDFlashQuantizeBf16ToQ8_0(source.data, device,
                                          source.num_elements, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  packed_bytes += total_bytes;
  return {
      .data = device,
      .type = core::GgmlType::kQ8_0,
      .num_elements = source.num_elements,
  };
}

void PackDFlashWeights(speculative::QwenDFlashWeights& weights,
                       std::vector<void*>& allocations,
                       std::size_t& packed_bytes) {
  std::string error;
  MatrixUpload upload{nullptr, nullptr, allocations, packed_bytes, &error, 0};
  speculative::BindDraftWeights(
      weights, true,
      [&](models::QwenTensorRef& tensor, const std::string& name,
          std::initializer_list<std::size_t> shape,
          core::weights::UploadRole role) {
        const auto columns = role == core::weights::UploadRole::kWidenBf16
                                 ? tensor.num_elements
                                 : *(shape.end() - 1);
        upload.Bind(tensor, name, columns, role);
        if (!upload.ok)
          throw std::runtime_error(error);
      });
}

}  // namespace

QwenDFlashGpuModel::QwenDFlashGpuModel(
    std::shared_ptr<const core::GgufReader> dflash_reader,
    std::shared_ptr<const QwenGpuModel> target_model,
    speculative::QwenDFlashWeights weights, std::vector<void*> allocations,
    std::size_t packed_weight_bytes)
    : dflash_reader_(std::move(dflash_reader)),
      target_model_(std::move(target_model)),
      weights_(std::move(weights)),
      allocations_(std::move(allocations)),
      packed_weight_bytes_(packed_weight_bytes) {}

QwenDFlashGpuModel::~QwenDFlashGpuModel() {
  for (void* pointer : allocations_) {
    if (pointer != nullptr) {
      (void)hipFree(pointer);
    }
  }
}

std::shared_ptr<const QwenDFlashGpuModel> QwenDFlashGpuModel::Create(
    std::shared_ptr<const core::GgufReader> dflash_reader,
    std::shared_ptr<const QwenGpuModel> target_model, std::string* error_msg) {
  if (dflash_reader == nullptr || target_model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash reader and target GPU model are required";
    }
    return nullptr;
  }
  auto raw_weights =
      speculative::QwenDFlashWeights::LoadFromGguf(*dflash_reader, error_msg);
  if (!raw_weights.has_value()) {
    return nullptr;
  }
  const auto& target_config = target_model->GetConfig();
  const auto& target_weights = target_model->GetWeights();
  const DFlashTargetBinding binding{
      .token_embedding = target_weights.token_embd,
      .output = target_weights.output,
      .output_rotation = target_weights.head_in_rotation,
      .hidden_size = target_config.hidden_size,
      .vocab_size = target_config.vocab_size,
      .generation_vocab_size = target_config.generation_vocab_size,
      .num_layers = target_config.num_layers,
  };
  auto reader = dflash_reader;
  return Build(std::move(reader), std::move(target_model),
               std::move(*raw_weights), binding, error_msg);
}

std::shared_ptr<const QwenDFlashGpuModel> QwenDFlashGpuModel::Create(
    const std::string& path, DFlashTargetBinding target,
    std::string* error_msg) {
  std::shared_ptr<const core::GgufReader> reader;
  std::optional<speculative::QwenDFlashWeights> raw_weights;
  if (speculative::IsSafetensorsDraft(path)) {
    raw_weights =
        speculative::QwenDFlashWeights::LoadFromSafetensors(path, error_msg);
  } else {
    auto opened = core::GgufReader::OpenFile(path, error_msg);
    if (opened == nullptr)
      return nullptr;
    reader = std::move(opened);
    raw_weights =
        speculative::QwenDFlashWeights::LoadFromGguf(*reader, error_msg);
  }
  if (!raw_weights.has_value())
    return nullptr;
  return Build(std::move(reader), nullptr, std::move(*raw_weights), target,
               error_msg);
}

std::shared_ptr<const QwenDFlashGpuModel> QwenDFlashGpuModel::Build(
    std::shared_ptr<const core::GgufReader> dflash_reader,
    std::shared_ptr<const QwenGpuModel> target_model,
    speculative::QwenDFlashWeights raw_weights,
    const DFlashTargetBinding& target, std::string* error_msg) {
  const auto& draft_config = raw_weights.config;
  if (target.hidden_size != draft_config.hidden_size ||
      target.vocab_size != draft_config.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg =
          "DFlash-2 target hidden/vocabulary dimensions do not match the "
          "draft";
    }
    return nullptr;
  }
  if (raw_weights.dflash_config.target_layer_ids.empty() ||
      raw_weights.dflash_config.target_layer_ids.back() >= target.num_layers) {
    if (error_msg != nullptr) {
      *error_msg =
          "DFlash-2 target layer taps exceed the target model layer count";
    }
    return nullptr;
  }
  if (target.token_embedding.empty() || target.output.empty()) {
    if (error_msg != nullptr)
      *error_msg = "DFlash-2 target embedding and head are required";
    return nullptr;
  }

  std::vector<void*> allocations;
  std::size_t packed_bytes = 0;
  try {
    speculative::QwenDFlashWeights weights = std::move(raw_weights);
    if (dflash_reader != nullptr) {
      for (const auto& region : dflash_reader->GetMappedRegions())
        core::PrefaultMappedRange(region.data, region.size);
    }

    // Pack all private DFlash matrices and vectors into GPU device memory
    PackDFlashWeights(weights, allocations, packed_bytes);
    // The host storage (a mapped safetensors file) is no longer read.
    weights.storage.reset();

    // Bind the target's device embedding and head for the tied weights.
    weights.config.generation_vocab_size = target.generation_vocab_size;
    weights.token_embedding = target.token_embedding;
    weights.output = target.output;
    weights.output_rotation = target.output_rotation;
    if (weights.output.exl3 == nullptr &&
        weights.output.type == core::GgmlType::kBF16 &&
        weights.output.num_elements %
                quant::QuantizedBlockElements(core::GgmlType::kQ8_0) ==
            0) {
      weights.output =
          QuantizeDraftHead(weights.output, allocations, packed_bytes);
    }

    auto model = std::shared_ptr<QwenDFlashGpuModel>(new QwenDFlashGpuModel(
        std::move(dflash_reader), std::move(target_model), std::move(weights),
        std::move(allocations), packed_bytes));
    model->target_owner_ = target.owner;
    return model;
  } catch (const std::exception& ex) {
    for (void* ptr : allocations) {
      if (ptr != nullptr)
        (void)hipFree(ptr);
    }
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return nullptr;
  }
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
