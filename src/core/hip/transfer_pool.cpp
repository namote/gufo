#include "src/core/hip/transfer_pool.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gufo::hip {
namespace {
void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
}  // namespace
namespace detail {
struct TransferPoolState {
  struct Slot {
    hipStream_t stream{};
    hipEvent_t event{};
    bool busy{};
    bool failed{};
  };
  std::mutex mutex;
  std::vector<Slot> slots;
  // Pairs quarantined after a failed query, record or drain; never more than
  // slots.size(). Written under `mutex`, read without it.
  std::atomic<std::size_t> retired{0};
  TransferPool::RetireObserver on_retire;
  ~TransferPoolState() {
    for (auto& slot : slots) {
      if (slot.stream) {
        (void)hipStreamSynchronize(slot.stream);
        (void)hipStreamDestroy(slot.stream);
      }
      if (slot.event)
        (void)hipEventDestroy(slot.event);
    }
  }
};
struct TransferLease {
  std::shared_ptr<TransferPoolState> state;
  std::size_t index;
  std::atomic<bool> failed{false};
  bool sealed{};
  bool claimed{};
  bool native_used{};
  hipStream_t bound_stream{};
  std::shared_ptr<void> bound_owner;
  TransferLease(std::shared_ptr<TransferPoolState> state, std::size_t index)
      : state(std::move(state)), index(index) {}
  auto& Slot() const { return state->slots[index]; }
  hipStream_t Stream() const {
    return bound_stream ? bound_stream : Slot().stream;
  }
  void Enqueue(void* destination, const void* source, std::size_t bytes,
               hipMemcpyKind kind) {
    const auto status =
        hipMemcpyAsync(destination, source, bytes, kind, Stream());
    if (status != hipSuccess)
      failed = true;
    Check(status);
  }
  cache::TransferResult Drain() noexcept {
    if (hipStreamSynchronize(Stream()) != hipSuccess)
      failed = true;
    return failed ? cache::TransferResult::kFailed
                  : cache::TransferResult::kSucceeded;
  }
  ~TransferLease() {
    // Metadata allocation may fail before any slot is claimed. Such a lease
    // must neither synchronize nor release another borrower's stream.
    if (!claimed)
      return;
    (void)Drain();
    std::size_t retired = 0;
    {
      const std::lock_guard lock(state->mutex);
      // A leased pair was not failed; a failure retires it once.
      if (failed && !Slot().failed) {
        Slot().failed = true;
        retired = state->retired.fetch_add(1, std::memory_order_relaxed) + 1;
      }
      Slot().busy = false;
    }
    if (retired != 0 && state->on_retire) {
      try {
        state->on_retire(retired, state->slots.size());
      } catch (...) {
        // Reporting must not escape a destructor; the counter still holds.
      }
    }
  }
};
}  // namespace detail
namespace {
class TransferSignal final : public cache::CompletionSignal {
public:
  explicit TransferSignal(std::shared_ptr<detail::TransferLease> lease)
      : lease_(std::move(lease)) {}
  bool Ready() const noexcept override {
    const auto status = hipEventQuery(lease_->Slot().event);
    if (status != hipSuccess && status != hipErrorNotReady)
      lease_->failed = true;
    // A query error is not proof that buffer access has stopped.
    return status == hipSuccess;
  }
  cache::TransferResult Wait() noexcept override {
    if (hipEventSynchronize(lease_->Slot().event) != hipSuccess)
      lease_->failed = true;
    // Drain also on error; adapters may have submitted work through Native.
    return lease_->Drain();
  }

private:
  std::shared_ptr<detail::TransferLease> lease_;
};
}  // namespace

cache::Completion TransferSlot::Transfer(
    bool load, cache::Stream& stream,
    const std::function<void(TransferStream&)>& copy) {
  auto& native = dynamic_cast<TransferStream&>(stream);
  return Submit(load, native, [&] {
    if (load)
      native.BindTo(destination_, owner_);
    copy(native);
    return native.Complete();
  });
}

TransferStream::TransferStream(std::shared_ptr<detail::TransferLease> lease)
    : lease_(std::move(lease)) {}
TransferStream::~TransferStream() {
  (void)Synchronize();
}
void TransferStream::BindTo(hipStream_t stream, std::shared_ptr<void> owner) {
  if (!stream || !owner)
    throw std::invalid_argument("bound transfer requires a stream owner");
  if (lease_->sealed || lease_->failed || lease_->native_used ||
      lease_->bound_stream)
    throw std::logic_error("transfer stream was already used");
  lease_->bound_stream = stream;
  lease_->bound_owner = std::move(owner);
}
hipStream_t TransferStream::Native() const {
  if (lease_->sealed || lease_->failed)
    throw std::logic_error("transfer stream is sealed or failed");
  lease_->native_used = true;
  return lease_->Stream();
}
cache::TransferResult TransferStream::Synchronize() noexcept {
  return lease_->Drain();
}
cache::Completion TransferStream::Complete() {
  const auto stream = Native();
  // Allocate host metadata before recording; on an allocation failure the
  // caller still owns the stream and must drain any Native work.
  auto signal = std::make_unique<TransferSignal>(lease_);
  const auto status = hipEventRecord(lease_->Slot().event, stream);
  lease_->sealed = true;
  if (status != hipSuccess) {
    lease_->failed = true;
    (void)Synchronize();
    Check(status);
  }
  return cache::Completion(std::move(signal));
}
cache::Completion TransferStream::Copy(void* destination, const void* source,
                                       std::size_t bytes,
                                       CopyDirection direction,
                                       std::size_t piece_bytes) {
  (void)Native();
  if (!piece_bytes || (bytes && (!destination || !source)) ||
      (direction != CopyDirection::kDeviceToHost &&
       direction != CopyDirection::kHostToDevice))
    throw std::invalid_argument("invalid bounded transfer");
  const auto kind = direction == CopyDirection::kDeviceToHost
                        ? hipMemcpyDeviceToHost
                        : hipMemcpyHostToDevice;
  try {
    for (std::size_t offset = 0; offset < bytes;) {
      const auto piece = std::min(piece_bytes, bytes - offset);
      lease_->Enqueue(static_cast<std::byte*>(destination) + offset,
                      static_cast<const std::byte*>(source) + offset, piece,
                      kind);
      offset += piece;
    }
    return Complete();
  } catch (...) {
    // Includes host metadata failure after some copies were already queued.
    (void)Synchronize();
    throw;
  }
}
std::optional<cache::Completion> TransferStream::Gather(
    std::span<const DeviceView> sources, std::span<std::byte> destination) {
  (void)Native();
  try {
    for (const auto source : sources) {
      if (source.empty() || source.size() > destination.size())
        throw std::invalid_argument("invalid device read size");
      lease_->Enqueue(destination.data(), source.data(), source.size(),
                      hipMemcpyDeviceToHost);
      destination = destination.subspan(source.size());
    }
    if (!destination.empty())
      throw std::invalid_argument("incomplete device read");
    return Complete();
  } catch (...) {
    (void)Synchronize();
    throw;
  }
}
TransferPool::TransferPool(std::size_t capacity, RetireObserver on_retire) {
  if (!capacity)
    throw std::invalid_argument("transfer pool requires a nonzero capacity");
  auto state = std::make_shared<detail::TransferPoolState>();
  state->on_retire = std::move(on_retire);
  state->slots.resize(capacity);
  for (auto& slot : state->slots) {
    Check(hipStreamCreateWithFlags(&slot.stream, hipStreamNonBlocking));
    Check(hipEventCreateWithFlags(&slot.event, hipEventDisableTiming));
  }
  state_ = std::move(state);
}
std::unique_ptr<TransferStream> TransferPool::TryAcquire(
    std::size_t keep_free) {
  const std::lock_guard lock(state_->mutex);
  const auto free = std::ranges::count_if(state_->slots, [](const auto& slot) {
    return !slot.busy && !slot.failed;
  });
  if (static_cast<std::size_t>(free) <= keep_free)
    return nullptr;
  for (std::size_t i = 0; i < state_->slots.size(); ++i) {
    auto& slot = state_->slots[i];
    if (slot.busy || slot.failed)
      continue;
    auto lease = std::make_shared<detail::TransferLease>(state_, i);
    // An unclaimed lease has no return-to-pool action on allocation failure.
    auto stream = std::unique_ptr<TransferStream>(new TransferStream(lease));
    slot.busy = true;
    lease->claimed = true;
    return stream;
  }
  return nullptr;
}
std::size_t TransferPool::RetiredSlots() const noexcept {
  return state_->retired.load(std::memory_order_relaxed);
}
std::size_t TransferPool::Capacity() const noexcept {
  return state_->slots.size();
}

}  // namespace gufo::hip
