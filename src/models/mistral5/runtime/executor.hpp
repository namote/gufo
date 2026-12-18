#ifndef GUFO_MODELS_MISTRAL5_RUNTIME_EXECUTOR_HPP_
#define GUFO_MODELS_MISTRAL5_RUNTIME_EXECUTOR_HPP_

// The device-resident Mistral 5 model and one session's forward passes.
// Weights are encoded at load into the formats their kernels read
// (DeviceModel); a Session owns its recurrent state, its MQA K/V and
// indexer key rows and the scratch of one pass. Every pass runs the bound
// programs of plan.hpp: the shared decoder trunk, and per block the shared
// family program of its mixer or feed-forward block.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/quant/mxfp4.hpp"
#include "src/models/mistral5/config.hpp"

namespace gufo::models::mistral5::runtime {

/// Capacities set at load.
struct LoadOptions {
  /// Positions a session holds (MQA K/V, indexer keys, selection masks);
  /// zero takes the model's max_position_embeddings.
  std::uint32_t context{};
  /// Rows of one prefill pass. TEMPORARY(unmeasured): the default 512 is
  /// not tuned on gfx1151; the combined pass measures it.
  std::uint32_t chunk_rows{512};
  /// Query rows one indexer selection launch scores at once: its score
  /// scratch is rows * context floats. Zero takes the rows whose scores
  /// fit in 64 MiB (TEMPORARY(unmeasured)), at least one.
  std::uint32_t selection_rows{};
  /// Whether a pass may return the logits of every row (validation probes);
  /// otherwise sessions hold one row of logits.
  bool all_row_logits{};
  /// Which nibble of a stored MXFP4 byte holds the even element.
  quant::Mxfp4Nibbles nibbles{quant::Mxfp4Nibbles::kLowEven};
  /// Host threads encoding weights at load; zero uses the hardware's.
  unsigned workers{};
};

class DeviceModel;

/// Loads the checkpoint at `directory` onto the device. Throws
/// std::runtime_error on a malformed or incomplete checkpoint, a shape no
/// kernel accepts or a device failure.
std::shared_ptr<const DeviceModel> LoadDeviceModel(
    const std::filesystem::path& directory, const LoadOptions& options);
const Config& ConfigOf(const DeviceModel& model);
/// Device bytes of the resident weights.
std::size_t ResidentBytes(const DeviceModel& model);
/// The load's capacities: positions per session and rows per pass.
std::uint32_t ContextOf(const DeviceModel& model);
std::uint32_t ChunkRowsOf(const DeviceModel& model);

/// What one pass returns: F32 logits ([rows][vocab]) of every row or of the
/// last row only, and optionally the readout hidden rows ([rows][hidden]).
struct PassOutput {
  bool all_rows{};
  float* logits{};  ///< host destination, or null for none
  float* hidden{};  ///< host destination, or null for none
};

class Session {
public:
  Session(std::shared_ptr<const DeviceModel> model, hipStream_t stream);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Device bytes of one session (state and pass scratch) for `model`.
  static std::size_t DeviceBytes(const DeviceModel& model);

  /// Runs `tokens` (at most the load's chunk rows, at least one) at the
  /// session's position and advances it. Throws std::length_error past the
  /// context, std::runtime_error when a launch fails; a failed pass leaves the
  /// session reset to position zero.
  void Forward(std::span<const std::int32_t> tokens, const PassOutput& out);
  /// Back to position zero with empty state.
  void Reset();
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  [[nodiscard]] std::uint32_t chunk_rows() const noexcept;
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }

private:
  struct Impl;
  std::shared_ptr<const DeviceModel> model_;
  hipStream_t stream_{};
  std::uint32_t position_{};
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::mistral5::runtime

#endif  // GUFO_MODELS_MISTRAL5_RUNTIME_EXECUTOR_HPP_
