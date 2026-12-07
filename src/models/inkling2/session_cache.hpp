// Gufo component-cache adapter for Inkling 2 Mini: checkpoint
// capture and restore of a session's state (see state_layout.hpp for the
// component layout).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "src/cache/codec_adapter.hpp"
#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/state_layout.hpp"

namespace gufo::models::inkling2 {

class SessionCache;

/// One execution slot: owns a Session and the state of an in-progress restore.
/// It installs itself as the session's hooks, so every write of rows is
/// announced to the cache first.
class Inkling2Slot final : public cache::CodecRestoreSlot, public SessionHooks {
public:
  Inkling2Slot(SessionCache& adapter, cache::MutationGuard& guard,
               std::unique_ptr<Session> session);
  ~Inkling2Slot() override;
  std::size_t ResidentDeviceBytes() const override {
    return session_->allocated_bytes();
  }
  [[nodiscard]] Session& session() { return *session_; }
  [[nodiscard]] const Session& session() const { return *session_; }
  void BeforeWrite(std::size_t first, std::size_t end) override;
  /// Where the generated text stands inside the model's block structure
  /// (runner.cpp Piece()). Part of the checkpoint metadata.
  Block block = Block::kIdle;

private:
  friend class SessionCache;
  friend class cache::CodecAdapter<Inkling2Slot>;
  struct BoundaryView {
    const Engine::PrefillCheckpoint* cp = nullptr;
    Block block = Block::kIdle;
  };
  [[nodiscard]] cache::Rows CapturePosition() const;
  void NotifyRows(bool overwrite);
  SessionCache& adapter_;
  std::unique_ptr<Session> session_;
  const BoundaryView* boundary = nullptr;
};

class SessionCache final : public cache::CodecAdapter<Inkling2Slot> {
public:
  /// `identity`: canonical bytes covering weights, tokenizer and template,
  /// state ABI, KV dtype and loop hyper-parameters (runner.cpp builds it).
  /// `durable`: the identity is stable across processes (artifact fingerprint
  /// known), so checkpoints may be persisted to disk.
  SessionCache(std::shared_ptr<Engine> engine, cache::Identity identity,
               bool durable, std::size_t plan_step);

  [[nodiscard]] Session& GetSession(cache::Slot&) const;
  [[nodiscard]] Inkling2Slot& AsSlot(cache::Slot&) const;
  [[nodiscard]] const StateLayout& layout() const { return layout_; }
  /// For the tests/cache tool.
  [[nodiscard]] Engine* engine_for_test() const { return engine_.get(); }

  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = durable_};
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override;
  [[nodiscard]] std::vector<cache::ComponentPosition>
  PrefillCheckpointPositions(const cache::Slot&,
                             cache::Rows boundary) const override;
  /// Runs `Engine::Forward` with in-pass checkpoints, exposing each boundary
  /// synchronously through the slot while `consume(index)` reads it.
  void PrefillThrough(cache::Slot&, std::span<const std::int32_t> tokens,
                      std::span<const std::size_t> boundaries,
                      std::span<const Block> blocks,
                      const std::function<void(std::size_t)>& consume,
                      const PrefillYield* yield = nullptr,
                      std::span<const InputRows> rows = {}) const;
  [[nodiscard]] bool OnlyRetained(const void*) const override;

private:
  Inkling2Slot& StateOf(cache::Slot& slot) const override {
    return AsSlot(slot);
  }
  void Fence() const override { engine_->Synchronize(); }
  void PrepareRestore(
      cache::RestoreSlot&,
      const std::vector<cache::ComponentPosition>& ordered) override;
  bool CommitRestore(cache::RestoreSlot&) override;
  bool ResetSlot(cache::RestoreSlot&) override;
  void RestoreRefused(cache::RestoreSlot&) override;

  friend class Inkling2Slot;
  Codec CodecFor(const StateComponent&) const;
  StateMeta Metadata(const Inkling2Slot&) const;
  std::shared_ptr<Engine> engine_;
  StateLayout layout_;
  bool durable_;
  std::size_t plan_step_;
};

}  // namespace gufo::models::inkling2
