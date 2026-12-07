#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/hip/matrix_upload.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/host_convert.hpp"
#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen/weight_map.hpp"

namespace gufo::hip {
namespace {

void ReleaseAllocations(std::vector<void*>& allocations) noexcept {
  for (void* allocation : allocations) {
    if (allocation != nullptr) {
      (void)hipFree(allocation);
    }
  }
  allocations.clear();
}

void PackPrivateWeights(speculative::QwenMtpWeights& weights,
                        std::vector<void*>& allocations,
                        std::size_t& packed_bytes) {
  std::string error;
  MatrixUpload upload{nullptr, nullptr, allocations, packed_bytes, &error, 0};
  models::qwen::VisitPredictionWeights(
      weights, [&](auto& ref, std::string_view name, std::size_t elements,
                   std::size_t row) {
        upload.Bind(ref, name, row ? row : elements,
                    row ? core::weights::UploadRole::kNextTokenMatrix
                        : core::weights::UploadRole::kWidenBf16);
        if (!upload.ok)
          throw std::runtime_error(error);
      });
}

}  // namespace

QwenMtpGpuModel::QwenMtpGpuModel(
    std::shared_ptr<const core::GgufReader> mtp_reader,
    std::shared_ptr<const QwenGpuModel> target_model,
    speculative::QwenMtpWeights weights, std::vector<void*> allocations,
    std::size_t packed_weight_bytes, double pack_time_seconds)
    : mtp_reader_(std::move(mtp_reader)),
      target_model_(std::move(target_model)),
      weights_(std::move(weights)),
      allocations_(std::move(allocations)),
      packed_weight_bytes_(packed_weight_bytes),
      pack_time_seconds_(pack_time_seconds) {}

QwenMtpGpuModel::~QwenMtpGpuModel() {
  ReleaseAllocations(allocations_);
}

std::shared_ptr<const QwenMtpGpuModel> QwenMtpGpuModel::Create(
    std::shared_ptr<const core::GgufReader> mtp_reader,
    std::shared_ptr<const QwenGpuModel> target_model, std::string* error_msg) {
  if (mtp_reader == nullptr || target_model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "MTP and target GPU models must not be null";
    }
    return nullptr;
  }
  auto weights =
      speculative::QwenMtpWeights::LoadFromGguf(*mtp_reader, error_msg);
  if (!weights.has_value()) {
    return nullptr;
  }
  const auto& target_weights = target_model->GetWeights();
  if (target_weights.head_in_rotation != nullptr) {
    if (error_msg != nullptr) {
      *error_msg = speculative::kMtpRotatedHeadError;
    }
    return nullptr;
  }
  if (target_weights.config.hidden_size != weights->config.hidden_size ||
      target_weights.config.vocab_size != weights->config.vocab_size ||
      target_weights.token_embd.empty() || target_weights.output.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "MTP and target GPU model dimensions are incompatible";
    }
    return nullptr;
  }

  std::vector<void*> allocations;
  std::size_t packed_bytes = 0;
  const auto start = std::chrono::steady_clock::now();
  try {
    PackPrivateWeights(*weights, allocations, packed_bytes);
  } catch (const std::exception& exception) {
    ReleaseAllocations(allocations);
    if (error_msg != nullptr) {
      *error_msg = exception.what();
    }
    return nullptr;
  }
  weights->config.generation_vocab_size =
      target_weights.config.generation_vocab_size;
  weights->token_embedding = target_weights.token_embd;
  weights->output = target_weights.output;
  const double pack_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();

  return std::shared_ptr<const QwenMtpGpuModel>(new QwenMtpGpuModel(
      std::move(mtp_reader), std::move(target_model), std::move(*weights),
      std::move(allocations), packed_bytes, pack_seconds));
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
