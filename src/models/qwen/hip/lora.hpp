#ifndef GUFO_MODELS_QWEN_HIP_LORA_HPP_
#define GUFO_MODELS_QWEN_HIP_LORA_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "src/core/adapt/lora_registry.hpp"
#include "src/families/decoder/operands.hpp"
#include "src/models/qwen/state.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/adapt/projection_terms.hpp"

namespace gufo::hip {

using QwenLoraDevice = adapt::LoraDevice;
using QwenLoraWord = ::gufo::kernels::rocm::adapt::LoraWord;

/// Tile of reusable plain scratch for the rotated output head.
inline constexpr std::uint32_t kQwenLoraHeadRows = 64;

/// Fold each rotated projection's input basis before device upload.
std::unique_ptr<const QwenLoraDevice> UploadQwenLoras(
    std::shared_ptr<const adapt::LoraRegistry> registry,
    const models::QwenModelWeights& weights, std::string* error);

// Full-attention and SSM layers bind different matrices at their input and
// writer.
enum class QwenSite { kInputs, kWriter, kGateUp, kDown, kHead, kCount };
using QwenBoundLayer = std::array<const adapt::ProjectionTerms*,
                                  static_cast<unsigned>(QwenSite::kCount)>;
using QwenLayerTerms =
    std::array<adapt::ProjectionTerms, static_cast<unsigned>(QwenSite::kCount)>;
struct QwenTermPlans {
  QwenTermPlans(const models::QwenModelWeights&, const QwenLoraDevice*);
  std::vector<QwenLayerTerms> layers;  // head at zero; layer l at l+1
  inline static const adapt::ProjectionTerms empty{};
  bool Has(unsigned index, QwenSite site) const {
    return !layers.empty() &&
           !layers[index][static_cast<unsigned>(site)].empty();
  }
  bool HasHead() const { return Has(0, QwenSite::kHead); }
  std::vector<QwenBoundLayer> Selection(
      const std::vector<bool>& matrix_mask) const;
};
struct QwenTermScratch {
  adapt::LoraDevice::Workspace workspace;
  std::vector<adapt::LoraDevice::Span> spans;
  std::vector<QwenBoundLayer> selected;
};
struct QwenTerms {
  const QwenLoraDevice* device{};
  QwenTermScratch* scratch{};
  std::span<const QwenBoundLayer> selected;
  std::span<const adapt::LoraDevice::Span> spans;
  float* t{};
  hipStream_t stream{};
  bool active() const { return device != nullptr; }
  const adapt::ProjectionTerms& Group(QwenSite site, unsigned layer) const {
    return device ? *selected[layer == adapt::kGlobalLayer ? 0 : 1 + layer]
                             [static_cast<unsigned>(site)]
                  : QwenTermPlans::empty;
  }
  using Output = families::decoder::ProjectionColumn;
  template<class T, std::size_t N>
  void Run(QwenSite site, unsigned layer, const T* x, std::size_t ldx,
           const Output (&outputs)[N], unsigned rows,
           unsigned first = 0) const {
    if (!device)
      return;
    std::array<adapt::TermOperand, N> operands{};
    for (std::size_t i = 0; i < N; ++i) {
      if constexpr (std::is_same_v<T, float>)
        operands[i].input.f32 = x;
      else
        operands[i].input.f16 = x;
      operands[i].columns = {outputs[i].y,
                             static_cast<unsigned>(outputs[i].stride), 0,
                             nullptr, 0};
    }
    Group(site, layer)
        .Run(device, scratch->workspace, stream, t, ldx, rows, operands, {},
             spans, first);
  }
};
/// The head's delta for `rows` pass rows from `first_row`: x is the plain
/// normed rows; with a rotated head (weights.head_in_rotation) the caller's
/// normed rows are rotated, so the plain rows are normed again from
/// `hidden` ([rows][hidden]) into `plain` ([kQwenLoraHeadRows][hidden]).
/// `logits` rows have `ldl` floats.
void QwenHeadLora(const QwenTerms& pass,
                  const models::QwenModelWeights& weights, const float* hidden,
                  const float* normed, float* plain, float* logits,
                  std::size_t ldl, std::uint32_t rows,
                  std::uint32_t first_row = 0);

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_LORA_HPP_
