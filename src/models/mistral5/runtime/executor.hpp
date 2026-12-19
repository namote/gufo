#ifndef GUFO_MODELS_MISTRAL5_RUNTIME_EXECUTOR_HPP_
#define GUFO_MODELS_MISTRAL5_RUNTIME_EXECUTOR_HPP_

// The device-resident Mistral 5 model and one session's forward passes.
// Weights are encoded at load into the formats their kernels read
// (DeviceModel); a Session owns its recurrent state, its MQA K/V and
// indexer key rows and the scratch of one pass. Every pass runs the bound
// programs of plan.hpp: the shared decoder trunk, and per block the shared
// family program of its mixer or feed-forward block.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/quant/mxfp4.hpp"
#include "src/models/mistral5/config.hpp"
#include "src/models/mistral5/runtime/vision.hpp"

namespace gufo::models::mistral5::runtime {

/// Output-head rows an MTP draft scores by default (LoadOptions::
/// draft_vocab): served greedy decode, fixed two drafts, seven prompts
/// (KNOWHOW "MTP draft vocabulary", 2026-12-19): 16384 / 32768 / 65536 rows
/// sum 360.7 / 364.7 / 357.7 tok/s against 315.4 over the whole head.
inline constexpr std::uint32_t kDraftVocabRows = 32768;
/// The prefill pass width a load takes by default: measured best at 8k
/// (2048 rows 1368 tok/s against 1305 at 1024 and 1328 at 4096, serving
/// shape, KNOWHOW "Mistral 5 Nano prefill", 2026-12-19). At least
/// 16 * experts / experts_per_token rows (820 here) also keeps the routed
/// experts on the 48-row bucket tiles (moe::HalfTileRows).
inline constexpr std::uint32_t kPrefillPassRows = 2048;
/// A default pass width leaves room for this many sessions of its size in
/// the memory free beside the weights.
inline constexpr std::uint32_t kSessionsBeside = 4;

/// Capacities set at load.
struct LoadOptions {
  /// Positions a session holds (MQA K/V, indexer keys, selection masks);
  /// zero takes the model's max_position_embeddings.
  std::uint32_t context{};
  /// Rows of one prefill pass. Zero takes kPrefillPassRows, halved at load
  /// while a session's width-dependent memory would take more than
  /// 1 / kSessionsBeside of the device memory left free beside the weights
  /// (PassRows in executor.cpp).
  std::uint32_t chunk_rows{};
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
  /// Output-head rows an MTP draft scores (core::speculative::
  /// HeadPriorRows, gathered at load); zero or at least the vocabulary
  /// scores the whole head. Verification always scores the whole head.
  std::uint32_t draft_vocab{kDraftVocabRows};
  /// Sessions whose decode or verification rows one pass may hold
  /// (Session::ForwardBatch): sizes the side lane's packed rows, the logits
  /// rows and the recurrent batch table of every session. One runs every
  /// pass on its own session.
  std::uint32_t batch_sessions{1};
  /// Which nibble of a stored MXFP4 byte holds the even element.
  quant::Mxfp4Nibbles nibbles{quant::Mxfp4Nibbles::kLowEven};
  /// Host threads encoding weights at load; zero uses the hardware's.
  unsigned workers{};
  /// Symmetric KVarN bits for trunk attention. Zero stores FP16.
  int kvarn_bits{};
};

class DeviceModel;

/// Loads the checkpoint at `directory` onto the device. Throws
/// std::runtime_error on a malformed or incomplete checkpoint, a shape no
/// kernel accepts or a device failure.
std::shared_ptr<const DeviceModel> LoadDeviceModel(
    const std::filesystem::path& directory, const LoadOptions& options);
const Config& ConfigOf(const DeviceModel& model);
int KvarnBitsOf(const DeviceModel& model);
VisionEncoder* VisionOf(const DeviceModel& model);
/// Device bytes of the resident weights.
std::size_t ResidentBytes(const DeviceModel& model);
/// The load's capacities: positions per session and rows per pass.
std::uint32_t ContextOf(const DeviceModel& model);
std::uint32_t ChunkRowsOf(const DeviceModel& model);
/// Rows of one MTP verification (1 + draft tokens); zero without MTP.
std::uint32_t VerifyRowsOf(const DeviceModel& model);
/// Sessions one batched pass may hold (LoadOptions::batch_sessions).
std::uint32_t BatchSessionsOf(const DeviceModel& model);
quant::Mxfp4Nibbles NibblesOf(const DeviceModel& model);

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
/// that need them are run: a prompt pass stores the cache rows of every
/// entry whose next token it holds (cache-only MTP rows, no expert or head
/// work), so it owes only its last; the next pass or draft supplies the
/// token after the owed entries and first stores their cache rows. A
/// session thus owes at most verify_rows() entries between calls, which a
/// continuation keeps (Owed). Verification passes record their recurrent
/// updates; Commit
/// keeps a prefix, and later passes overwrite the attention rows past it.
class Session {
public:
  /// The committed target and MTP prefixes are append-only between these
  /// calls. Uncommitted verification rows are never part of either prefix.
  class RowGuard {
  public:
    virtual void BeforeRewind(std::uint32_t position,
                              std::uint32_t mtp_entry) = 0;
    virtual void ReleaseRows() noexcept = 0;

  protected:
    ~RowGuard() = default;
  };
  Session(std::shared_ptr<const DeviceModel> model, hipStream_t stream,
          RowGuard* guard = nullptr);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Device bytes of one session (state and pass scratch) for `model`.
  static std::size_t DeviceBytes(const DeviceModel& model);

  /// Runs `tokens` (at most the load's chunk rows, at least one) at the
  /// session's position and advances it. Throws std::length_error past the
  /// context, std::runtime_error when a launch fails; a failed pass leaves the
  /// session reset to position zero.
  void Forward(std::span<const std::int32_t> tokens, const PassOutput& out,
               ImageRows images = {});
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
  /// and `token` (the previous draft). Writes the draft head's logits
  /// (draft_rows() of them).
  void Draft(std::int32_t token, std::span<float> logits);
  /// Logits of one draft, and the token id of each (empty: logit i is
  /// token i, the whole head).
  [[nodiscard]] std::uint32_t draft_rows() const noexcept;
  [[nodiscard]] std::span<const std::int32_t> draft_ids() const noexcept;
  /// Verifies `tokens` (the anchor and 1..draft_tokens drafts) at the
  /// session's position in one pass, recording the recurrent updates;
  /// `rows` receives every row's logits ([tokens][vocab]). The session then
  /// takes only Commit. A failed pass resets the session.
  void Verify(std::span<const std::int32_t> tokens, std::span<float> rows);
  /// Keeps the first `keep` (1..rows) verified tokens and advances past them.
  /// The recurrent restore is queued on stream(), not awaited: readers of
  /// RecurrentState/ConvolutionHistory on another stream wait for it.
  void Commit(std::uint32_t keep);

  /// One session's rows in a batched pass: a decode row (Advance), or with
  /// `verify` a verification's anchor and drafts (Verify, then Commit).
  /// `logits` receives one row per token.
  struct BatchRows {
    Session* session{};
    std::span<const std::int32_t> tokens;
    std::span<float> logits;
    bool verify{};
  };
  /// Runs the rows of up to batch_sessions distinct sessions of one model in
  /// one pass: the projections, experts and head over every row, each
  /// session's recurrent state, convolution history, attention and indexer
  /// rows its own. Each session ends as its own Advance or Verify would
  /// leave it. Throws as those do before running anything; a failed pass
  /// resets every session of the batch.
  static void ForwardBatch(std::span<const BatchRows> lanes);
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

  // ------------------------------------- continuation (cache components)
  /// One device tensor of the session's state.
  struct StateSpan {
    std::byte* data{};
    std::size_t bytes{};
  };
  /// Recurrent block `block`'s state and convolution history.
  [[nodiscard]] StateSpan RecurrentState(std::uint32_t block) const;
  [[nodiscard]] StateSpan ConvolutionHistory(std::uint32_t block) const;
  /// K and V planes, FP16 index keys and optional packed records of
  /// attention block `block`, or of the MTP module (MtpCache).
  struct AttentionRows {
    std::byte *key{}, *value{}, *index{};
    std::size_t kv_row{}, index_row{};  ///< bytes per row
    std::byte* records{};               ///< group zero reserved for the sink
  };
  [[nodiscard]] AttentionRows Cache(std::uint32_t block) const;
  [[nodiscard]] AttentionRows MtpCache() const;
  /// The MTP entries [mtp_position(), position()) the held hidden rows owe:
  /// their target hidden rows (device, contiguous F32) and the tokens at
  /// positions (mtp_position(), position()), which all but the last join.
  struct OwedEntries {
    const std::byte* hidden{};
    std::uint32_t rows{};
    std::span<const std::int32_t> tokens;
  };
  [[nodiscard]] OwedEntries Owed() const;
  /// Device rows a restore loads `rows` owed hidden rows into.
  [[nodiscard]] std::byte* OwedHiddenRows(std::uint32_t rows) const;
  /// Whether a verification awaits its commit (no coherent frontier).
  [[nodiscard]] bool verifying() const noexcept;
  /// Takes the frontier of restored state: every tensor above was loaded
  /// (the owed hidden rows at OwedHiddenRows), the session's stream is idle.
  /// `owed_tokens` as Owed(). Throws std::invalid_argument for a frontier
  /// outside the context or owing more rows than a pass holds.
  void RestoreFrontier(std::uint32_t position, std::uint32_t mtp_entry,
                       std::span<const std::int32_t> owed_tokens);

private:
  void Pass(std::span<const std::int32_t> tokens, const PassOutput& out,
            bool verify, ImageRows images = {});
  void Fail() noexcept;
  struct Impl;
  std::shared_ptr<const DeviceModel> model_;
  hipStream_t stream_{};
  RowGuard* guard_{};
  std::uint32_t position_{};
  std::unique_ptr<Impl> impl_;
};

/// Runs every pass kind once on a temporary session (a two-row prompt
/// chunk, a decode row and, with the MTP module, a draft and a two-row
/// verification): HIP loads each kernel unit's code object on its first
/// launch, which otherwise falls into the first request's time to first
/// token. Serving sessions are untouched; the temporary one is freed.
void WarmUp(const std::shared_ptr<const DeviceModel>& model);

}  // namespace gufo::models::mistral5::runtime

#endif  // GUFO_MODELS_MISTRAL5_RUNTIME_EXECUTOR_HPP_
