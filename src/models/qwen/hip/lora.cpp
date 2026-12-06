#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/lora.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "src/models/qwen/adaptation.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"

namespace gufo::hip {
namespace {

namespace lora = kernels::rocm::adapt;
using adapt::MatrixRole;

}  // namespace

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
  return adapt::LoraDevice::Upload(std::move(registry),
                                   weights.config.num_layers,
                                   std::size_t{2} << 20, error, fold);
}

QwenLoraPass::QwenLoraPass(const QwenLoraDevice* device,
                           std::span<const QwenLoraRows> rows, float* t,
                           hipStream_t stream)
    : device_(device), t_(t), stream_(stream) {
  if (rows.size() > rows_.size())
    throw std::invalid_argument("LoRA pass exceeds eight sessions");
  if (device_ == nullptr)
    return;
  count_ = rows.size();
  std::copy(rows.begin(), rows.end(), rows_.begin());
  union_.assign(device_->MatrixCount(), false);
  for (const auto& r : rows) {
    if (r.words == nullptr || r.mask == nullptr)
      continue;
    for (std::size_t m = 0; m < union_.size() && m < r.mask->size(); ++m)
      if ((*r.mask)[m])
        union_[m] = true;
  }
  const int head =
      device_->Matrix(MatrixRole::kOutputHead, adapt::kGlobalLayer);
  for (std::size_t m = 0; m < union_.size(); ++m) {
    if (!union_[m])
      continue;
    active_ = true;
    layers_ = layers_ || static_cast<int>(m) != head;
  }
  if (active_ && t_ == nullptr)
    throw std::logic_error("LoRA pass without a delta scratch");
}

bool QwenLoraPass::Adapts(MatrixRole role, std::uint32_t layer) const noexcept {
  if (!active_)
    return false;
  const int m = device_->Matrix(role, layer);
  return m >= 0 && union_[static_cast<std::size_t>(m)];
}

bool QwenLoraPass::AdaptsAny(std::initializer_list<MatrixRole> roles,
                             std::uint32_t layer) const noexcept {
  return std::ranges::any_of(
      roles, [&](MatrixRole role) { return Adapts(role, layer); });
}

void QwenLoraPass::After(MatrixRole role, std::uint32_t layer, const float* x,
                         std::size_t ldx, float* y, std::size_t ldy,
                         std::uint32_t rows, std::uint32_t first_row) const {
  AfterRows(role, layer, x, ldx, y, ldy, rows, first_row);
}

void QwenLoraPass::After(MatrixRole role, std::uint32_t layer, const __half* x,
                         std::size_t ldx, float* y, std::size_t ldy,
                         std::uint32_t rows, std::uint32_t first_row) const {
  AfterRows(role, layer, x, ldx, y, ldy, rows, first_row);
}

template<typename X>
void QwenLoraPass::AfterRows(MatrixRole role, std::uint32_t layer, const X* x,
                             std::size_t ldx, float* y, std::size_t ldy,
                             std::uint32_t rows,
                             std::uint32_t first_row) const {
  if (!active_ || rows == 0)
    return;
  const int m = device_->Matrix(role, layer);
  if (m < 0 || !union_[static_cast<std::size_t>(m)])
    return;
  const auto words_of = [&](const QwenLoraRows& r) -> const QwenLoraWord* {
    if (r.words == nullptr || r.mask == nullptr ||
        static_cast<std::size_t>(m) >= r.mask->size() ||
        !(*r.mask)[static_cast<std::size_t>(m)])
      return nullptr;
    return r.words + static_cast<std::size_t>(m) * lora::kMaxSessionLoras;
  };
  std::array<lora::LoraSpan, lora::kMaxSpans> spans{};
  for (std::size_t i = 0; i < count_; ++i) {
    auto end = rows_[i].end_row;
    spans[i] = {end <= first_row ? 0U : std::min(end - first_row, rows),
                words_of(rows_[i])};
  }
  adapt::LoraInput input{};
  if constexpr (std::is_same_v<X, float>)
    input.f32 = x;
  else
    input.f16 = x;
  const adapt::LoraColumns col{y, static_cast<std::uint32_t>(ldy),
                               device_->Out(m), nullptr, 0};
  std::string error;
  if (!device_->Apply(stream_, t_, std::span(spans.data(), count_), input,
                      static_cast<std::uint32_t>(ldx), rows, std::span(&col, 1),
                      {}, &error))
    throw std::invalid_argument(error);
}

void QwenHeadLora(const QwenLoraPass& pass,
                  const models::QwenModelWeights& weights, const float* hidden,
                  const float* normed, float* plain, float* logits,
                  std::size_t ldl, std::uint32_t rows,
                  std::uint32_t first_row) {
  if (!pass.Adapts(MatrixRole::kOutputHead, adapt::kGlobalLayer) || rows == 0)
    return;
  const std::size_t hidden_size = weights.config.hidden_size;
  const float* x = normed;
  if (weights.head_in_rotation != nullptr) {
    if (plain == nullptr || rows > kQwenLoraHeadRows)
      throw std::logic_error("LoRA head rows exceed the plain-row scratch");
    LaunchBatchedRMSNorm(
        hidden, static_cast<const float*>(weights.output_norm.data), plain,
        nullptr, rows, hidden_size, 1e-6F, pass.stream());
    x = plain;
  }
  pass.After(MatrixRole::kOutputHead, adapt::kGlobalLayer, x, hidden_size,
             logits, ldl, rows, first_row);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
