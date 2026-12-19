#ifndef GUFO_MODELS_MISTRAL5_CONTINUATION_ADAPTER_HPP_
#define GUFO_MODELS_MISTRAL5_CONTINUATION_ADAPTER_HPP_

// The serving cache's view of Mistral 5 sessions (cache::Adapter): one
// session per slot, its components as ContinuationLayout declares them.
// A disk capture can read completed append rows in place. Private tensors,
// including the FP16 sink and ring, and partial chunks go through the
// transfer pool. Restore guards the old rows before loading any new ones.

#include <memory>
#include <vector>

#include "src/cache/slot_adapter.hpp"
#include "src/core/hip/snapshot_transfer.hpp"
#include "src/core/hip/transfer_pool.hpp"
#include "src/models/mistral5/continuation.hpp"
#include "src/models/mistral5/runtime/executor.hpp"

namespace gufo::models::mistral5 {

/// The layout of `model`'s sessions.
[[nodiscard]] ContinuationLayout LayoutOf(const runtime::DeviceModel& model);

/// One cache slot: a session and the F32 logits of its last row.
class ContinuationSlot final : public hip::TransferSlot,
                               private runtime::Session::RowGuard {
public:
  ContinuationSlot(cache::MutationGuard& guard,
                   std::shared_ptr<const runtime::DeviceModel> model,
                   std::shared_ptr<const ContinuationLayout> layout,
                   std::shared_ptr<hip::SnapshotTransfer> restore);
  ~ContinuationSlot() override;
  [[nodiscard]] std::size_t ResidentDeviceBytes() const override;

  /// The session for a model call: throws std::logic_error during a
  /// restore, after a failed one or while a transfer reads or writes it.
  [[nodiscard]] runtime::Session& Execute();
  /// The last row's logits; empty when the frontier cannot select a token
  /// (between prompt passes, after a reset).
  std::vector<float> logits;

private:
  friend class ContinuationAdapter;
  void BeforeRewind(std::uint32_t position, std::uint32_t mtp_entry) override;
  void ReleaseRows() noexcept override;
  std::shared_ptr<const runtime::DeviceModel> model_;
  std::shared_ptr<const ContinuationLayout> layout_;
  hipStream_t stream_{};
  runtime::Session session_;
  /// Restore staging: the loaded metadata and logits, taken at commit.
  std::vector<std::byte> metadata_;
  std::vector<float> restored_logits_;
};

class ContinuationAdapter final : public cache::SlotAdapterBase {
public:
  /// `identity` is ContinuationIdentity of LayoutOf(*model).
  ContinuationAdapter(std::shared_ptr<const runtime::DeviceModel> model,
                      cache::Identity identity);

  [[nodiscard]] ContinuationSlot& SlotOf(
      cache::Slot& slot, const runtime::DeviceModel* owner = nullptr) const;
  [[nodiscard]] const ContinuationLayout& layout() const noexcept {
    return *layout_;
  }

  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = true};
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot& slot, cache::Rows first,
      cache::Rows end) const override;
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(const cache::Slot&,
                                                      cache::ComponentId,
                                                      std::size_t offset,
                                                      std::span<std::byte>,
                                                      cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(cache::Slot&,
                                                   cache::ComponentId,
                                                   std::size_t offset,
                                                   std::span<const std::byte>,
                                                   cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(
      const cache::Slot&, cache::ComponentId, cache::Rows first,
      cache::Rows end, std::span<std::byte>, cache::Stream&) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot&, cache::ComponentId, cache::Rows first,
      cache::Rows end) const override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte>,
                                             cache::Stream&) override;

private:
  cache::RestoreSlot& StateOf(cache::Slot& slot) const override {
    return SlotOf(slot);
  }
  void PrepareRestore(
      cache::RestoreSlot&,
      const std::vector<cache::ComponentPosition>& ordered) override;
  bool CommitRestore(cache::RestoreSlot&) override;
  bool ResetSlot(cache::RestoreSlot&) override;

  /// The frontier of a slot whose state a capture may read.
  [[nodiscard]] ContinuationFrontier Readable(
      const ContinuationSlot& slot) const;
  /// The device rows of an append component from row zero.
  [[nodiscard]] std::byte* RowBase(const ContinuationSlot& slot,
                                   const ContinuationComponent& c) const;

  std::shared_ptr<const runtime::DeviceModel> model_;
  std::shared_ptr<const ContinuationLayout> layout_;
  cache::Rows chunk_;
};

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_CONTINUATION_ADAPTER_HPP_
