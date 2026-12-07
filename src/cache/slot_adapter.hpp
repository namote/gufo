#pragma once

#include <atomic>
#include <functional>
#include <mutex>
#include <utility>

#include "src/cache/adapter.hpp"

namespace gufo::cache {

// End row of each fixed-capacity pass over [first, end).
[[nodiscard]] std::vector<Rows> PrefillChunks(Rows first, Rows end,
                                              Rows capacity);

class RestoreSlot : public Slot {
public:
  explicit RestoreSlot(MutationGuard& guard) : guard(guard) {}
  [[nodiscard]] bool IsValid() const noexcept override {
    return !restoring && !failed;
  }
  mutable std::mutex restore_mutex;
  MutationGuard& guard;
  bool restoring{};
  std::atomic<bool> failed{};
  std::atomic<std::size_t> pending{};
  std::vector<ComponentPosition> expected;
  using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;
  std::vector<Coverage> coverage;
};

// Async copies keep a slot busy until their completions settle. Drain before
// releasing model storage or an in-pass checkpoint view.
class AsyncRestoreSlot : public RestoreSlot {
public:
  using RestoreSlot::RestoreSlot;
  ~AsyncRestoreSlot() override { Drain(); }
  Completion Submit(bool load, Stream&, const std::function<Completion()>&);
  void Drain() noexcept;

private:
  struct Job;
  class Signal;
  std::mutex jobs_mutex_;
  std::vector<std::shared_ptr<Job>> jobs_;
};

class SlotAdapterBase : public Adapter {
public:
  [[nodiscard]] std::span<const ComponentDescriptor> Components() const final {
    return descriptors_;
  }
  [[nodiscard]] Identity CompatibilityIdentity() const final {
    return identity_;
  }
  void BeginRestore(Slot&, std::span<const ComponentPosition>) final;
  bool Validate(Slot&, std::span<const ComponentPosition>) final;
  bool Invalidate(Slot&) noexcept final;

protected:
  explicit SlotAdapterBase(Identity identity);
  Identity identity_;
  std::vector<ComponentDescriptor> descriptors_;

private:
  virtual RestoreSlot& StateOf(Slot&) const = 0;
  virtual void PrepareRestore(
      RestoreSlot&, const std::vector<ComponentPosition>& ordered) = 0;
  virtual bool CommitRestore(RestoreSlot&) = 0;
  virtual void RestoreRefused(RestoreSlot&) {}
  virtual bool ResetSlot(RestoreSlot&) = 0;
};
}  // namespace gufo::cache
