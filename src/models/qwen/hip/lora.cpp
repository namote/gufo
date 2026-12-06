#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/lora.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "src/models/qwen/adaptation.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"

namespace gufo::hip {
namespace {

namespace lora = kernels::rocm::adapt;
using adapt::MatrixRole;

constexpr std::size_t kRoles = static_cast<std::size_t>(MatrixRole::kCount);

static_assert(lora::kMaxSessionLoras == adapt::kMaxSessionLoras);
static_assert(lora::kMaxRank == adapt::kMaxLoraRank);

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

std::size_t IndexOf(MatrixRole role, std::uint32_t layer) {
  const std::size_t l = layer == adapt::kGlobalLayer ? 0 : layer + 1;
  return l * kRoles + static_cast<std::size_t>(role);
}

}  // namespace

std::unique_ptr<const QwenLoraDevice> QwenLoraDevice::Upload(
    std::shared_ptr<const adapt::LoraRegistry> registry,
    const models::QwenModelWeights& weights, std::string* error) {
  if (!registry || registry->empty())
    return nullptr;
  std::unique_ptr<QwenLoraDevice> device(new QwenLoraDevice());
  device->registry_ = registry;
  device->layers_ = weights.config.num_layers;
  device->index_.assign((std::size_t{device->layers_} + 1) * kRoles, -1);
  for (const auto* m : registry->AdaptedMatrices()) {
    if (m->id.layer != adapt::kGlobalLayer && m->id.layer >= device->layers_) {
      SetError(error, "LoRA target " + m->tensor + " is outside the model");
      return nullptr;
    }
    device->index_[IndexOf(m->id.role, m->id.layer)] =
        static_cast<int>(device->matrices_.size());
    device->matrices_.push_back(m->id);
    device->out_.push_back(m->out);
  }
  const auto adapters = registry->adapters();
  device->slot_.assign(adapters.size(),
                       std::vector<std::int32_t>(device->matrices_.size(), -1));
  std::vector<QwenLoraSlot> slots;
  const auto upload = [&](std::span<const float> values,
                          const std::string& what) -> __half* {
    std::vector<__half> halves(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!(std::fabs(values[i]) <= 65504.0f)) {
        SetError(error, what + " exceeds the F16 range");
        return nullptr;
      }
      halves[i] = __float2half(values[i]);
    }
    void* p = nullptr;
    if (hipMalloc(&p, std::max<std::size_t>(1, halves.size()) *
                          sizeof(__half)) != hipSuccess) {
      SetError(error, what + ": LoRA allocation failed");
      return nullptr;
    }
    device->allocations_.push_back(p);
    if (hipMemcpy(p, halves.data(), halves.size() * sizeof(__half),
                  hipMemcpyHostToDevice) != hipSuccess) {
      SetError(error, what + ": LoRA upload failed");
      return nullptr;
    }
    return static_cast<__half*>(p);
  };
  std::vector<float> folded;
  for (std::size_t a = 0; a < adapters.size(); ++a) {
    for (const auto& resolved : adapters[a].targets) {
      const auto& t = *resolved.target;
      const auto id = resolved.matrix->id;
      const int matrix = device->Matrix(id.role, id.layer);
      if (matrix < 0 || t.experts != 0) {
        SetError(error, "LoRA target " + t.tensor + " has no runtime hook");
        return nullptr;
      }
      const std::string what = adapters[a].name + " " + t.tensor;
      std::span<const float> a_rows = t.a;
      // A rotated input group: A' rows = H·D·a, so A' x' = A x for the
      // rotated rows x' = H·D·x the route materialises.
      if (const auto* signs = models::qwen::LoraInputSigns(weights, id)) {
        folded.assign(t.a.begin(), t.a.end());
        if (!models::qwen::FoldLoraInputRotation(folded, t.rank, t.in, signs)) {
          SetError(error, what +
                              ": rotated input width is not a multiple "
                              "of 128");
          return nullptr;
        }
        a_rows = folded;
      }
      auto* da = upload(a_rows, what + " A");
      auto* db = da != nullptr ? upload(t.b, what + " B") : nullptr;
      if (db == nullptr)
        return nullptr;
      device->slot_[a][matrix] = static_cast<std::int32_t>(slots.size());
      slots.push_back({da, db, t.rank, t.in, t.out, 0, t.scale});
    }
  }
  std::uint32_t max_rank = 0;
  for (const auto& slot : slots)
    max_rank = std::max(max_rank, slot.rank);
  device->t_rank_ = lora::LoraTRank(max_rank);
  void* table = nullptr;
  if (hipMalloc(&table, std::max<std::size_t>(1, slots.size()) *
                            sizeof(QwenLoraSlot)) != hipSuccess) {
    SetError(error, "LoRA slot table allocation failed");
    return nullptr;
  }
  device->allocations_.push_back(table);
  device->slots_ = static_cast<QwenLoraSlot*>(table);
  if (hipMemcpy(table, slots.data(), slots.size() * sizeof(QwenLoraSlot),
                hipMemcpyHostToDevice) != hipSuccess) {
    SetError(error, "LoRA slot table upload failed");
    return nullptr;
  }
  if (LoadQwenLoraCodeObject() != hipSuccess) {
    SetError(error, "LoRA kernels failed to load");
    return nullptr;
  }
  return device;
}

std::uint32_t QwenLoraDevice::ChunkRows() const noexcept {
  const std::size_t row = std::size_t{lora::kMaxSessionLoras} * t_rank_;
  return static_cast<std::uint32_t>(
      std::max<std::size_t>(64, kQwenLoraScratchBytes / (row * sizeof(float))));
}

std::size_t QwenLoraDevice::ScratchFloats() const noexcept {
  return std::size_t{ChunkRows()} * lora::kMaxSessionLoras * t_rank_;
}

QwenLoraDevice::~QwenLoraDevice() {
  for (void* p : allocations_)
    if (p != nullptr)
      (void)hipFree(p);
}

int QwenLoraDevice::Matrix(MatrixRole role,
                           std::uint32_t layer) const noexcept {
  if (role >= MatrixRole::kCount ||
      (layer != adapt::kGlobalLayer && layer >= layers_))
    return -1;
  return index_[IndexOf(role, layer)];
}

std::vector<QwenLoraWord> QwenLoraDevice::Words(
    const adapt::SessionLoras& loras, std::vector<bool>* mask) const {
  if (loras.entries.size() > lora::kMaxSessionLoras)
    throw std::invalid_argument("too many stacked LoRA adapters");
  const std::size_t count = matrices_.size();
  std::vector<QwenLoraWord> words(count * lora::kMaxSessionLoras,
                                  QwenLoraWord{-1, 0.0f});
  mask->assign(count, false);
  for (std::size_t j = 0; j < loras.entries.size(); ++j) {
    const auto& entry = loras.entries[j];
    if (entry.adapter >= slot_.size())
      throw std::invalid_argument("LoRA adapter is not loaded");
    for (std::size_t m = 0; m < count; ++m) {
      const auto slot = slot_[entry.adapter][m];
      if (slot < 0)
        continue;
      words[m * lora::kMaxSessionLoras + j] = {slot, entry.scale};
      (*mask)[m] = true;
    }
  }
  return words;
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
  const std::uint32_t cols = device_->Out(m);
  const std::uint32_t chunk = device_->ChunkRows();
  const std::uint32_t t_rank = device_->TRank();
  std::array<QwenLoraSpan, lora::kMaxSpans> local{};
  for (std::uint32_t done = 0; done < rows; done += chunk) {
    const std::uint32_t n = std::min(chunk, rows - done);
    const std::uint32_t first = first_row + done;
    bool any = false;
    std::uint32_t previous = 0;
    for (std::size_t i = 0; i < count_; ++i) {
      const auto end = rows_[i].end_row;
      const std::uint32_t rel = end <= first ? 0U : std::min(end - first, n);
      local[i] = {rel, words_of(rows_[i])};
      // The span holds rows of this chunk.
      any = any || (local[i].words != nullptr && rel > previous);
      previous = std::max(previous, rel);
    }
    if (!any)
      continue;
    const auto spans = std::span<const QwenLoraSpan>(local.data(), count_);
    LaunchQwenLoraShrink(x + std::size_t{done} * ldx,
                         static_cast<std::uint32_t>(ldx), device_->slots(),
                         spans, t_, n, stream_, t_rank);
    LaunchQwenLoraExpand(y + std::size_t{done} * ldy,
                         static_cast<std::uint32_t>(ldy), cols,
                         device_->slots(), spans, t_, n, stream_, t_rank);
  }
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
