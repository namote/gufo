#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/lora.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <stdexcept>

#include "src/models/qwen/adaptation.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"

namespace gufo::hip {

std::unique_ptr<const QwenLoraDevice> UploadQwenLoras(
    std::shared_ptr<const adapt::LoraRegistry> registry,
    const models::QwenModelWeights& weights, std::string* error) {
  const auto fold = [&](const adapt::ResolvedTarget& target,
                        std::vector<float>& folded, std::vector<float>&,
                        std::string* detail) {
    const auto& t = *target.target;
    if (t.experts != 0) {
      if (detail)
        *detail = "LoRA target " + t.tensor + " has no runtime hook";
      return false;
    }
    if (const auto* signs =
            models::qwen::LoraInputSigns(weights, target.matrix->id)) {
      folded = t.a;
      if (!models::qwen::FoldLoraInputRotation(folded, t.rank, t.in, signs)) {
        if (detail)
          *detail = t.tensor + ": rotated input width is not a multiple of 128";
        return false;
      }
    }
    return true;
  };
  return adapt::LoraDevice::Upload(
      std::move(registry), weights.config.num_layers, std::size_t{2} << 20,
      error, fold, adapt::MatrixRole::kCount, hipMalloc, 1,
      QwenGpuArena::PassRows(weights.config.context_length));
}

QwenTermPlans::QwenTermPlans(const models::QwenModelWeights& weights,
                             const QwenLoraDevice* device) {
  if (!device)
    return;
  layers.resize(weights.layers.size() + 1);
  using R = adapt::MatrixRole;
  const auto bind = [&](unsigned layer, QwenSite site,
                        std::initializer_list<R> roles) {
    layers[layer == adapt::kGlobalLayer ? 0 : layer + 1]
          [static_cast<unsigned>(site)]
              .Bind(*device, layer, roles);
  };
  bind(adapt::kGlobalLayer, QwenSite::kHead, {R::kOutputHead});
  for (unsigned l = 0; l < weights.layers.size(); ++l) {
    if (weights.layers[l].is_full_attention) {
      bind(l, QwenSite::kInputs, {R::kAttnQ, R::kAttnK, R::kAttnV});
      bind(l, QwenSite::kWriter, {R::kAttnOut});
    } else {
      bind(l, QwenSite::kInputs,
           {R::kAttnQkv, R::kAttnGate, R::kSsmAlpha, R::kSsmBeta});
      bind(l, QwenSite::kWriter, {R::kSsmOut});
    }
    bind(l, QwenSite::kGateUp, {R::kFfnGate, R::kFfnUp});
    bind(l, QwenSite::kDown, {R::kFfnDown});
  }
}
std::vector<QwenBoundLayer> QwenTermPlans::Selection(
    const std::vector<bool>& mask) const {
  std::vector<QwenBoundLayer> result(layers.size());
  for (std::size_t l = 0; l < layers.size(); ++l)
    for (std::size_t s = 0; s < layers[l].size(); ++s)
      result[l][s] =
          !mask.empty() && layers[l][s].Active(mask) ? &layers[l][s] : &empty;
  return result;
}
void QwenHeadLora(const QwenTerms& pass,
                  const models::QwenModelWeights& weights, const float* hidden,
                  const float* normed, float* plain, float* logits,
                  std::size_t ldl, std::uint32_t rows,
                  std::uint32_t first_row) {
  if (pass.Group(QwenSite::kHead, adapt::kGlobalLayer).empty() || rows == 0)
    return;
  const std::size_t hidden_size = weights.config.hidden_size;
  if (!weights.head_in_rotation) {
    pass.Run(QwenSite::kHead, adapt::kGlobalLayer, normed, hidden_size,
             {{logits, ldl}}, rows, first_row);
    return;
  }
  if (!plain)
    throw std::logic_error("rotated LoRA head requires plain-row scratch");
  for (std::uint32_t first = 0; first < rows;) {
    const auto count = std::min(kQwenLoraHeadRows, rows - first);
    LaunchBatchedRMSNorm(hidden + std::size_t{first} * hidden_size,
                         static_cast<const float*>(weights.output_norm.data),
                         plain, nullptr, count, hidden_size, 1e-6F,
                         pass.stream);
    pass.Run(QwenSite::kHead, adapt::kGlobalLayer, plain, hidden_size,
             {{logits + std::size_t{first} * ldl, ldl}}, count,
             first_row + first);
    first += count;
  }
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
