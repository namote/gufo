#pragma once

// Per-session multi-LoRA of the Inkling 2 engine (plan/shared/survey/host.md
// section 3.2): device residency of every loaded adapter (LoraDevice,
// uploaded once and shared by every session) and the launch helper the
// engine's hooks call (LoraRun). A session's device words ([matrix]
// [kMaxSessionLoras] slot and scale, Engine::ConfigureLora) pick its
// adapters; rows of sessions without words are left untouched, so an
// unadapted row of a mixed batch keeps its bits.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/adapt/lora_registry.hpp"
#include "src/kernels/rocm/adapt/lora_types.hpp"

namespace gufo::models::inkling2 {

using LoraSlot = kernels::rocm::adapt::LoraSlot;
using LoraWord = kernels::rocm::adapt::LoraWord;
using LoraSpan = kernels::rocm::adapt::LoraSpan;
using LoraRows = kernels::rocm::adapt::LoraRows;

/// Rows per shrink/expand launch pair; a delta scratch holds this many rows
/// of kernels::rocm::adapt::kTRowFloats floats.
inline constexpr std::uint32_t kLoraChunkRows = 64;

/// Every loaded adapter of one engine, A and B as F16.
class LoraDevice {
public:
  /// Uploads every adapter of `registry` (resolved on AdaptationSchemaFor of
  /// a model with `layers` physical layers). Null with *error set when an
  /// adapter names a matrix without a hook or an upload fails.
  [[nodiscard]] static std::unique_ptr<const LoraDevice> Upload(
      std::shared_ptr<const adapt::LoraRegistry> registry, std::uint32_t layers,
      std::string* error);
  ~LoraDevice();
  LoraDevice(const LoraDevice&) = delete;
  LoraDevice& operator=(const LoraDevice&) = delete;

  [[nodiscard]] const std::shared_ptr<const adapt::LoraRegistry>& registry()
      const noexcept {
    return registry_;
  }
  [[nodiscard]] std::size_t MatrixCount() const noexcept {
    return matrices_.size();
  }
  /// Index of (role, layer) among the adapted matrices; -1 when no adapter
  /// adapts it. `layer` is adapt::kGlobalLayer for the head.
  [[nodiscard]] int Matrix(adapt::MatrixRole role,
                           std::uint32_t layer) const noexcept;
  /// Output rows of matrix `m` (an index from Matrix()).
  [[nodiscard]] std::uint32_t Out(int m) const noexcept {
    return out_[static_cast<std::size_t>(m)];
  }
  [[nodiscard]] const LoraSlot* slots() const noexcept { return slots_; }
  /// A session's words for `loras` (MatrixCount() x kMaxSessionLoras, slot
  /// -1 for none) and, in *mask, the matrices they adapt. Throws
  /// std::invalid_argument for an adapter outside the registry or too many
  /// stacked adapters.
  [[nodiscard]] std::vector<LoraWord> Words(const adapt::SessionLoras& loras,
                                            std::vector<bool>* mask) const;

private:
  LoraDevice() = default;
  std::shared_ptr<const adapt::LoraRegistry> registry_;
  std::vector<adapt::MatrixId> matrices_;
  std::vector<std::uint32_t> out_;
  std::vector<std::vector<std::int32_t>> slot_;  ///< [adapter][matrix]
  std::vector<int> index_;  ///< [(layer + 1) * roles + role], head at 0
  std::uint32_t layers_{0};
  std::vector<void*> allocations_;
  LoraSlot* slots_{nullptr};
};

/// y[row][c] += the stacked deltas of `rows` rows for c in [0, cols):
/// spans (end rows relative to the first row, at most kMaxSpans, words null
/// for rows left alone) over x rows [rows / max(map.x_div, 1)][ldx] (map:
/// see LoraRows) and y rows [rows][ldy]; `colmap` (may be null) maps column
/// c onto B row colmap[c]. Runs in chunks of kLoraChunkRows rows through the
/// scratch `t` ([kLoraChunkRows][kTRowFloats]). Launches nothing for spans
/// without words.
void LoraRun(hipStream_t stream, const LoraSlot* slots, float* t,
             std::span<const LoraSpan> spans, const float* x, std::size_t ldx,
             float* y, std::size_t ldy, std::uint32_t cols, std::uint32_t rows,
             LoraRows map = {}, const std::int32_t* colmap = nullptr);

/// Loads the LoRA code object (at upload, never during a graph capture).
hipError_t LoadLoraCodeObject() noexcept;

}  // namespace gufo::models::inkling2
