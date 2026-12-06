#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/lora.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <stdexcept>

#include "src/models/qwen/adaptation.hpp"
#include "src/models/qwen/hip/executor.hpp"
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
  return adapt::LoraDevice::Upload(
      std::move(registry), weights.config.num_layers, std::size_t{2} << 20,
      error, fold, MatrixRole::kCount, hipMalloc, 1,
      QwenGpuArena::PassRows(weights.config.context_length));
}

QwenLoraPass::QwenLoraPass(const QwenLoraDevice* device,
                           std::span<const QwenLoraRows> rows, float* t,
                           hipStream_t stream)
    : device_(device), t_(t), stream_(stream) {
  if (device_ == nullptr)
    return;
  rows_.assign(rows.begin(), rows.end());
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
  if (!active_)
    return;
  const Output output{role, y, ldy};
  adapt::LoraDevice::ProjectionView projection;
  AfterOutputs(layer, {x, nullptr}, ldx, rows, first_row, std::span(&output, 1),
               std::span(&projection, 1));
}

void QwenLoraPass::After(MatrixRole role, std::uint32_t layer, const __half* x,
                         std::size_t ldx, float* y, std::size_t ldy,
                         std::uint32_t rows, std::uint32_t first_row) const {
  if (!active_)
    return;
  const Output output{role, y, ldy};
  adapt::LoraDevice::ProjectionView projection;
  AfterOutputs(layer, {nullptr, x}, ldx, rows, first_row, std::span(&output, 1),
               std::span(&projection, 1));
}

void QwenLoraPass::AfterOutputs(
    std::uint32_t layer, adapt::LoraInput input, std::size_t ldx,
    std::uint32_t rows, std::uint32_t first_row,
    std::span<const Output> outputs,
    std::span<adapt::LoraDevice::ProjectionView> projections) const {
  std::size_t used = 0;
  for (const auto& out : outputs) {
    const int m = device_->Matrix(out.role, layer);
    if (m < 0 || !union_[m])
      continue;
    std::vector<lora::LoraSpan> spans(rows_.size());
    bool any = false;
    std::uint32_t previous = 0;
    for (std::size_t i = 0; i < rows_.size(); ++i) {
      const auto& r = rows_[i];
      const auto end =
          r.end_row <= first_row ? 0U : std::min(r.end_row - first_row, rows);
      const bool active = r.words && r.mask &&
                          static_cast<std::size_t>(m) < r.mask->size() &&
                          (*r.mask)[m];
      any |= active && end > previous;
      previous = end;
      spans[i] = {end, active ? r.words + static_cast<std::size_t>(m) *
                                              lora::kMaxSessionLoras
                              : nullptr};
    }
    if (!any)
      continue;
    const adapt::LoraColumns col{out.y, static_cast<std::uint32_t>(out.ldy),
                                 device_->Out(m), nullptr, 0};
    projections[used++] = adapt::LoraDevice::Projection(spans, col);
  }
  if (used == 0 || rows == 0)
    return;
  std::string error;
  if (!device_->ApplyGroup(stream_, t_, input, static_cast<std::uint32_t>(ldx),
                           rows, projections.first(used), {}, &error))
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
  if (!weights.head_in_rotation) {
    pass.After(MatrixRole::kOutputHead, adapt::kGlobalLayer, normed,
               hidden_size, logits, ldl, rows, first_row);
    return;
  }
  if (!plain)
    throw std::logic_error("rotated LoRA head requires plain-row scratch");
  for (std::uint32_t first = 0; first < rows;) {
    const auto count = std::min(kQwenLoraHeadRows, rows - first);
    LaunchBatchedRMSNorm(hidden + std::size_t{first} * hidden_size,
                         static_cast<const float*>(weights.output_norm.data),
                         plain, nullptr, count, hidden_size, 1e-6F,
                         pass.stream());
    pass.After(MatrixRole::kOutputHead, adapt::kGlobalLayer, plain, hidden_size,
               logits + std::size_t{first} * ldl, ldl, count,
               first_row + first);
    first += count;
  }
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
