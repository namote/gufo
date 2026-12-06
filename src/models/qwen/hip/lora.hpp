#ifndef GUFO_MODELS_QWEN_HIP_LORA_HPP_
#define GUFO_MODELS_QWEN_HIP_LORA_HPP_

// Per-session multi-LoRA of the Qwen 27B runtime: device residency of every
// loaded adapter (QwenLoraDevice, shared by every session of a model), and the
// after-matrix hooks of one forward pass (QwenLoraPass) over the rows of its
// sessions. Each session owns its device words ([matrix][kMaxSessionLoras] slot
// and scale), which the shrink/expand kernels read at run time, so a captured
// decode graph follows changes of adapters and scales; only a change of the set
// of adapted matrices changes the launched kernels (and the graph key).
//
// Inputs: every hook reads the matrix input as its route leaves it. For a
// prism-rotated input group (QwenLayerRotation) that is the rotated row, so
// Upload folds the group's rotation into A (A' = A·D·H, as the loader folds
// ssm_alpha/ssm_beta). The head reads plain normed rows on every route
// (QwenHeadLora), the same rows the DFlash drafter hands its head delta.

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/adapt/lora_registry.hpp"
#include "src/models/qwen/state.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/adapt/lora_device.hpp"

namespace gufo::hip {

using QwenLoraDevice = adapt::LoraDevice;
using QwenLoraWord = kernels::rocm::adapt::LoraWord;

/// Rows of a session's plain head-input scratch (a verification pass of
/// eight sessions with eight rows each at most).
inline constexpr std::uint32_t kQwenLoraHeadRows = 64;

/// Fold each rotated projection's input basis before device upload.
std::unique_ptr<const QwenLoraDevice> UploadQwenLoras(
    std::shared_ptr<const adapt::LoraRegistry> registry,
    const models::QwenModelWeights& weights, std::string* error);

/// One session's rows of a pass: rows [previous end_row, end_row) read
/// `words` ([matrix][kMaxSessionLoras], null for a session without LoRA)
/// where `mask` (one bit per QwenLoraDevice matrix) is set.
struct QwenLoraRows {
  std::uint32_t end_row{0};
  const QwenLoraWord* words{nullptr};
  const std::vector<bool>* mask{nullptr};
};

/// The after-matrix hooks of one forward pass. A default pass, or one whose
/// sessions adapt nothing, is inactive: every query answers false and every
/// hook launches nothing, so unadapted passes keep their routes and kernels.
class QwenLoraPass {
public:
  QwenLoraPass() = default;
  /// `rows` (at most kernels::rocm::adapt::kMaxSpans sessions, end rows
  /// ascending), the pass's delta scratch `t` (ScratchFloats() of the
  /// device) and the stream every hook launches on. Throws
  /// std::invalid_argument for too many sessions.
  QwenLoraPass(const QwenLoraDevice* device, std::span<const QwenLoraRows> rows,
               float* t, hipStream_t stream);

  [[nodiscard]] bool active() const noexcept { return active_; }
  /// Whether some session of the pass adapts (role, layer).
  [[nodiscard]] bool Adapts(adapt::MatrixRole role,
                            std::uint32_t layer) const noexcept;
  [[nodiscard]] bool AdaptsAny(std::initializer_list<adapt::MatrixRole> roles,
                               std::uint32_t layer) const noexcept;
  /// Whether some session adapts any layer matrix (not the head).
  [[nodiscard]] bool AdaptsLayers() const noexcept { return layers_; }
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }

  /// y[row][c] += the stacked deltas of (role, layer) for pass rows
  /// [first_row, first_row + rows): x rows [rows][ldx] are the matrix input,
  /// y rows [rows][ldy] its output columns [0, out). Launches nothing when
  /// no session of those rows adapts the matrix.
  void After(adapt::MatrixRole role, std::uint32_t layer, const float* x,
             std::size_t ldx, float* y, std::size_t ldy, std::uint32_t rows,
             std::uint32_t first_row = 0) const;
  /// The same from F16 input rows (the FP16 prefill's staged rows).
  void After(adapt::MatrixRole role, std::uint32_t layer, const __half* x,
             std::size_t ldx, float* y, std::size_t ldy, std::uint32_t rows,
             std::uint32_t first_row = 0) const;

  struct Output {
    adapt::MatrixRole role;
    float* y;
    std::size_t ldy;
  };

  template<std::size_t N>
  void AfterGroup(std::uint32_t layer, const float* x, std::size_t ldx,
                  std::uint32_t rows, const Output (&outputs)[N]) const {
    if (!active_)
      return;
    std::array<kernels::rocm::adapt::LoraDecodeProjection, N> projections;
    AfterOutputs(layer, {x, nullptr}, ldx, rows, 0, outputs, projections);
  }

private:
  void AfterOutputs(
      std::uint32_t layer, adapt::LoraInput input, std::size_t ldx,
      std::uint32_t rows, std::uint32_t first_row,
      std::span<const Output> outputs,
      std::span<kernels::rocm::adapt::LoraDecodeProjection> projections) const;
  const QwenLoraDevice* device_{nullptr};
  std::array<QwenLoraRows, kernels::rocm::adapt::kMaxSpans> rows_{};
  std::size_t count_{0};
  std::vector<bool> union_;  ///< per device matrix: some session adapts it
  float* t_{nullptr};
  hipStream_t stream_{nullptr};
  bool active_{false};
  bool layers_{false};
};

/// The head's delta for `rows` pass rows from `first_row`: x is the plain
/// normed rows; with a rotated head (weights.head_in_rotation) the caller's
/// normed rows are rotated, so the plain rows are normed again from
/// `hidden` ([rows][hidden]) into `plain` ([kQwenLoraHeadRows][hidden]).
/// `logits` rows have `ldl` floats.
void QwenHeadLora(const QwenLoraPass& pass,
                  const models::QwenModelWeights& weights, const float* hidden,
                  const float* normed, float* plain, float* logits,
                  std::size_t ldl, std::uint32_t rows,
                  std::uint32_t first_row = 0);

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_LORA_HPP_
