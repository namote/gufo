// The Inkling 2 instances of the shared multi-LoRA kernels and their host
// side (lora.hpp). Engines without adapters never launch them;
// LoraDevice::Upload loads this unit's code object before any decode graph
// capture.
#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "src/kernels/rocm/adapt/lora.hpp"
#include "src/models/inkling2/hip/lora.hpp"

namespace gufo::models::inkling2 {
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

std::unique_ptr<const LoraDevice> LoraDevice::Upload(
    std::shared_ptr<const adapt::LoraRegistry> registry, std::uint32_t layers,
    std::string* error) {
  if (!registry || registry->empty())
    return nullptr;
  std::unique_ptr<LoraDevice> device(new LoraDevice());
  device->registry_ = registry;
  device->layers_ = layers;
  device->index_.assign((std::size_t{layers} + 1) * kRoles, -1);
  for (const auto* m : registry->AdaptedMatrices()) {
    if (m->id.layer != adapt::kGlobalLayer && m->id.layer >= layers) {
      SetError(error, "LoRA target " + m->tensor + " is outside the model");
      return nullptr;
    }
    if (!m->adaptable) {
      SetError(error, "LoRA target " + m->tensor + " has no runtime hook");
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
  std::vector<LoraSlot> slots;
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
  for (std::size_t a = 0; a < adapters.size(); ++a) {
    for (const auto& resolved : adapters[a].targets) {
      const auto& t = *resolved.target;
      const auto id = resolved.matrix->id;
      const int matrix = device->Matrix(id.role, id.layer);
      if (matrix < 0) {
        SetError(error, "LoRA target " + t.tensor + " has no runtime hook");
        return nullptr;
      }
      const std::string what = adapters[a].name + " " + t.tensor;
      auto* da = upload(t.a, what + " A");
      auto* db = da != nullptr ? upload(t.b, what + " B") : nullptr;
      if (db == nullptr)
        return nullptr;
      device->slot_[a][matrix] = static_cast<std::int32_t>(slots.size());
      slots.push_back({da, db, t.rank, t.in, t.out, t.experts, t.scale});
    }
  }
  void* table = nullptr;
  if (hipMalloc(&table, std::max<std::size_t>(1, slots.size()) *
                            sizeof(LoraSlot)) != hipSuccess) {
    SetError(error, "LoRA slot table allocation failed");
    return nullptr;
  }
  device->allocations_.push_back(table);
  device->slots_ = static_cast<LoraSlot*>(table);
  if (hipMemcpy(table, slots.data(), slots.size() * sizeof(LoraSlot),
                hipMemcpyHostToDevice) != hipSuccess) {
    SetError(error, "LoRA slot table upload failed");
    return nullptr;
  }
  if (LoadLoraCodeObject() != hipSuccess) {
    SetError(error, "LoRA kernels failed to load");
    return nullptr;
  }
  return device;
}

LoraDevice::~LoraDevice() {
  for (void* p : allocations_)
    if (p != nullptr)
      (void)hipFree(p);
}

int LoraDevice::Matrix(MatrixRole role, std::uint32_t layer) const noexcept {
  if (role >= MatrixRole::kCount ||
      (layer != adapt::kGlobalLayer && layer >= layers_))
    return -1;
  return index_[IndexOf(role, layer)];
}

std::vector<LoraWord> LoraDevice::Words(const adapt::SessionLoras& loras,
                                        std::vector<bool>* mask) const {
  if (loras.entries.size() > lora::kMaxSessionLoras)
    throw std::invalid_argument("too many stacked LoRA adapters");
  const std::size_t count = matrices_.size();
  std::vector<LoraWord> words(count * lora::kMaxSessionLoras,
                              LoraWord{-1, 0.0f});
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

void LoraRun(hipStream_t stream, const LoraSlot* slots, float* t,
             std::span<const LoraSpan> spans, const float* x, std::size_t ldx,
             float* y, std::size_t ldy, std::uint32_t cols, std::uint32_t rows,
             LoraRows map, const std::int32_t* colmap) {
  if (spans.size() > lora::kMaxSpans)
    throw std::invalid_argument("LoRA launch exceeds eight sessions");
  const std::uint32_t x_div = map.x_div > 1 ? map.x_div : 1;
  if (kLoraChunkRows % x_div != 0)
    throw std::invalid_argument("LoRA rows per input row do not divide 64");
  std::array<LoraSpan, lora::kMaxSpans> local{};
  for (std::uint32_t done = 0; done < rows; done += kLoraChunkRows) {
    const std::uint32_t n = std::min(kLoraChunkRows, rows - done);
    bool any = false;
    std::uint32_t previous = 0;
    for (std::size_t i = 0; i < spans.size(); ++i) {
      const auto end = spans[i].end_row;
      const std::uint32_t rel = end <= done ? 0U : std::min(end - done, n);
      local[i] = {rel, spans[i].words};
      any = any || (spans[i].words != nullptr && rel > previous);
      previous = std::max(previous, rel);
    }
    if (!any)
      continue;
    const auto chunk = std::span<const LoraSpan>(local.data(), spans.size());
    const LoraRows chunk_map{map.ids != nullptr ? map.ids + done : nullptr,
                             map.x_div};
    lora::LaunchLoraShrink(x + std::size_t{done / x_div} * ldx,
                           static_cast<std::uint32_t>(ldx), slots, chunk, t, n,
                           stream, chunk_map);
    lora::LaunchLoraExpand(y + std::size_t{done} * ldy,
                           static_cast<std::uint32_t>(ldy), cols, colmap, 0,
                           slots, chunk, t, n, stream, chunk_map);
  }
}

hipError_t LoadLoraCodeObject() noexcept {
  hipFuncAttributes attributes{};
  if (const auto status = hipFuncGetAttributes(
          &attributes, reinterpret_cast<const void*>(lora::LoraShrinkKernel));
      status != hipSuccess)
    return status;
  return hipFuncGetAttributes(
      &attributes, reinterpret_cast<const void*>(lora::LoraExpandKernel));
}

}  // namespace gufo::models::inkling2
