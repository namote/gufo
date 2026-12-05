#ifndef GUFO_MODELS_QWEN4EXP_CONTINUATION_ADAPTER_HPP_
#define GUFO_MODELS_QWEN4EXP_CONTINUATION_ADAPTER_HPP_

#include <mutex>

#include "src/cache/adapter.hpp"
#include "src/core/hip/transfer_pool.hpp"
#include "src/models/qwen4exp/continuation_layout.hpp"
#include "src/models/qwen4exp/engine.hpp"

namespace gufo::models::qwen4exp {

// The caller supplies the complete artifact/tokenizer/template identity. The
// adapter adds its state ABI, context and execution policy. Slots own public
// model sessions, so the runner uses the same Sync/Decode API as legacy
// serving.
class ContinuationAdapter final : public cache::Adapter {
public:
  ContinuationAdapter(std::shared_ptr<Model>, core::SessionMode,
                      std::uint32_t context, cache::Identity,
                      std::shared_ptr<hip::KvBlockPool> pool = {});
  ~ContinuationAdapter() override;
  [[nodiscard]] Session& GetSession(cache::Slot&);
  std::uint32_t ReserveKvRows(cache::Slot&, std::uint32_t rows,
                              std::uint32_t margin);
  std::uint32_t ReleaseKvReservation(cache::Slot&) noexcept;
  [[nodiscard]] std::size_t MappedKvBlocks(const cache::Slot&) const;
  // Capture synchronously while the coherent boundary is exposed; settle
  // all transfers before the callback returns and the shared arena is reused.
  void PrefillThrough(cache::Slot&, std::span<const std::int32_t>,
                      std::uint32_t boundary, const std::function<void()>&);
  [[nodiscard]] std::vector<ContinuationBackingClass> BackingPlan(
      std::size_t ram_bytes) const {
    return layout_.BackingPlan(ram_bytes, model_->DecodeConcurrency());
  }
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override;
  [[nodiscard]] std::vector<cache::ComponentPosition>
  PrefillCheckpointPositions(const cache::Slot&, cache::Rows) const override;
  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(const cache::Slot&,
                                                      cache::ComponentId,
                                                      std::size_t,
                                                      std::span<std::byte>,
                                                      cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(cache::Slot&,
                                                   cache::ComponentId,
                                                   std::size_t,
                                                   std::span<const std::byte>,
                                                   cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(
      const cache::Slot&, cache::ComponentId, cache::Rows first,
      cache::Rows end, std::span<std::byte>, cache::Stream&) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot&, cache::ComponentId, cache::Rows,
      cache::Rows) const override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte>,
                                             cache::Stream&) override;
  [[nodiscard]] RetainedRows RetainRows(const cache::Slot&, cache::ComponentId,
                                        cache::Rows,
                                        cache::Rows) const override;
  [[nodiscard]] bool RetainsRows(cache::ComponentId) const override;
  [[nodiscard]] cache::Rows RetainedTokenRows(cache::ComponentId,
                                              cache::Rows) const override;
  [[nodiscard]] bool OnlyRetained(const void*) const override;
  [[nodiscard]] bool Validate(
      cache::Slot&, std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override;

private:
  class State;
  struct RetainedBlock;
  struct Region;
  [[nodiscard]] State& As(cache::Slot&) const;
  [[nodiscard]] const State& As(const cache::Slot&) const;
  [[nodiscard]] const ContinuationComponent& Component(
      cache::ComponentId) const;
  [[nodiscard]] Region PrivateRegion(State&, const ContinuationComponent&,
                                     bool loading) const;
  [[nodiscard]] void* RowData(State&, const ContinuationComponent&) const;
  /// The rows of an append component `native` holds: KVarN record groups,
  /// pooled blocks, or positions of the trunk or draft block.
  [[nodiscard]] static std::uint32_t FrontierRows(const rocm::Session& native,
                                                  ContinuationPart part);
  [[nodiscard]] cache::Completion Transfer(
      State&, bool load, cache::Stream&,
      const std::function<void(gufo::hip::TransferStream&)>&);
  [[nodiscard]] Region RowRegion(State&, const ContinuationComponent&,
                                 cache::Rows first, cache::Rows end) const;
  [[nodiscard]] cache::Rows BlockRows(const ContinuationComponent&) const;
  mutable std::mutex retained_mutex_;
  mutable std::vector<std::weak_ptr<RetainedBlock>> retained_;
  std::shared_ptr<Model> model_;
  std::shared_ptr<hip::KvBlockPool> kv_pool_;
  core::SessionMode mode_;
  std::uint32_t context_;
  ContinuationLayout layout_;
  std::vector<cache::ComponentDescriptor> descriptors_;
  cache::Identity identity_;
};
}  // namespace gufo::models::qwen4exp
#endif
