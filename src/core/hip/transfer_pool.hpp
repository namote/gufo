#ifndef GUFO_CORE_HIP_TRANSFER_POOL_HPP_
#define GUFO_CORE_HIP_TRANSFER_POOL_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <functional>
#include <memory>

#include "src/cache/slot_adapter.hpp"

namespace gufo::hip {
namespace detail {
struct TransferPoolState;
struct TransferLease;
}  // namespace detail

enum class CopyDirection { kDeviceToHost, kHostToDevice };

// One stream/event pair per transfer. Caller orders access to this object;
// different leases may run concurrently. Sources must already be ready and
// stay immutable; retain all buffers until completion settles. A lease accepts
// one completion only. Complete seals Native submissions too.
class TransferStream final : public cache::Stream {
public:
  ~TransferStream() override;
  // Before any Native submission, use an existing execution stream instead of
  // the pool's stream. Retain its owner until both this lease and completion
  // are released; synchronization and error draining use the bound stream.
  void BindTo(hipStream_t, std::shared_ptr<void> owner);
  [[nodiscard]] hipStream_t Native() const;
  [[nodiscard]] cache::TransferResult Synchronize() noexcept override;
  [[nodiscard]] cache::Completion Complete();
  [[nodiscard]] cache::Completion Copy(void* destination, const void* source,
                                       std::size_t bytes, CopyDirection,
                                       std::size_t piece_bytes);
  [[nodiscard]] std::optional<cache::Completion> Gather(
      std::span<const DeviceView>, std::span<std::byte>) override;

private:
  friend class TransferPool;
  explicit TransferStream(std::shared_ptr<detail::TransferLease>);
  std::shared_ptr<detail::TransferLease> lease_;
};

class TransferSlot : public cache::AsyncRestoreSlot {
public:
  TransferSlot(cache::MutationGuard& guard, hipStream_t destination,
               std::shared_ptr<void> owner)
      : AsyncRestoreSlot(guard),
        destination_(destination),
        owner_(std::move(owner)) {}
  cache::Completion Transfer(bool load, cache::Stream&,
                             const std::function<void(TransferStream&)>&);

private:
  hipStream_t destination_;
  std::shared_ptr<void> owner_;
};

class TransferPool {
public:
  // Called once per retired pair, outside the pool lock, with the number of
  // pairs retired so far and the capacity. It must not call back into the
  // pool's leases; exceptions are swallowed.
  using RetireObserver =
      std::function<void(std::size_t retired, std::size_t capacity)>;

  // Creates all nonblocking streams and timing-disabled events at startup.
  explicit TransferPool(std::size_t capacity, RetireObserver on_retire = {});
  // Returns null on exhaustion, or when fewer than keep_free other pairs
  // would stay free (checked and claimed under one lock). No HIP
  // allocation/stream/event creation here. A pair returns only after BOTH
  // stream and completion release their lease. Failed pairs are quarantined
  // rather than reused.
  [[nodiscard]] std::unique_ptr<TransferStream> TryAcquire(
      std::size_t keep_free = 0);

  // Pairs quarantined after a HIP error so far; at most Capacity(). Once
  // Capacity() - keep_free pairs are retired, TryAcquire(keep_free) declines
  // every request for the rest of the process.
  [[nodiscard]] std::size_t RetiredSlots() const noexcept;
  [[nodiscard]] std::size_t Capacity() const noexcept;

private:
  std::shared_ptr<detail::TransferPoolState> state_;
};

}  // namespace gufo::hip
#endif
