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
  /// Drafts of one MTP verification (--draft-tokens): loads the MTP module,
  /// its attention cache and verification rows of 1 + draft_tokens with
  /// recurrent rollback records. Zero loads no MTP module.
  std::uint32_t draft_tokens{};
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

/// One session: the target's state, and with the MTP module its draft cache.
///
/// MTP entry j (DEFINITION h, depth 1) joins the target hidden of position j
/// with token j + 1; its attention cache rows are the module's own. The
/// session keeps the hidden rows of its last target pass until the entries
/// that need them are run: the next pass or draft supplies the token after
/// them and first stores their cache rows (cache-only MTP rows, no expert or
/// head work). Verification passes record their recurrent updates; Commit
/// keeps a prefix, and later passes overwrite the attention rows past it.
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

  // ------------------------------------------------ MTP (draft_tokens > 0)
  /// Rows of one verification pass (1 + draft_tokens); zero without MTP.
  [[nodiscard]] std::uint32_t verify_rows() const noexcept;
  /// One decode row: Forward of `token` with its logits in `logits`.
  void Advance(std::int32_t token, std::span<float> logits);
  /// One MTP pass: the first after a target pass runs the entries its
  /// hidden rows still owe, `token` following the last of them (the anchor);
  /// each later one runs the next entry from the previous draft's output
  /// and `token` (the previous draft). Writes the head's logits.
  void Draft(std::int32_t token, std::span<float> logits);
  /// Verifies `tokens` (the anchor and 1..draft_tokens drafts) at the
  /// session's position in one pass, recording the recurrent updates;
  /// `rows` receives every row's logits ([tokens][vocab]). The session then
  /// takes only Commit. A failed pass resets the session.
  void Verify(std::span<const std::int32_t> tokens, std::span<float> rows);
  /// Keeps the first `keep` (1..rows) verified tokens and advances past them.
  void Commit(std::uint32_t keep);
  /// MTP entries done (the draft module's cache frontier) and a rewind to
  /// an earlier one whose target hidden row the session still holds.
  [[nodiscard]] std::uint32_t mtp_position() const noexcept;
  void MtpRewind(std::uint32_t position);
  [[nodiscard]] std::uint32_t vocab() const noexcept;
  /// Positions left before the context capacity.
  [[nodiscard]] std::uint32_t room() const noexcept;
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  [[nodiscard]] std::uint32_t chunk_rows() const noexcept;
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }

private:
  void Pass(std::span<const std::int32_t> tokens, const PassOutput& out,
            bool verify);
  void Fail() noexcept;
  struct Impl;
  std::shared_ptr<const DeviceModel> model_;
  hipStream_t stream_{};
  std::uint32_t position_{};
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::mistral5::runtime

#endif  // GUFO_MODELS_MISTRAL5_RUNTIME_EXECUTOR_HPP_
