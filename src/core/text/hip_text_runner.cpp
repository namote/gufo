#include "src/core/text/hip_text_runner.hpp"

namespace gufo::server {

namespace {
MemoryHeadroom ImageHeadroomFor(std::size_t deferred) {
  std::size_t free = 0, total = 0;
  if (hipMemGetInfo(&free, &total) != hipSuccess)
    throw std::runtime_error("cannot query image memory headroom");
  // Host: RAM left to the OS. Device: hip::kDispatchReserve, the device
  // heap kept free for driver command submission (heap_placement.hpp).
  return ComputeMemoryHeadroom(HostAvailableBytes(), kHostSnapshotHeadroomBytes,
                               free, gufo::hip::kDispatchReserve, deferred);
}
}  // namespace

MemoryCheck HipTextModelRunner::CheckRequestMemory(
    RequestMemoryClaim claim, bool releasable_elsewhere) const {
  return image_memory_->Check(
      claim, [this] { return ImageHeadroomFor(DeferredRequestBytes()); },
      releasable_elsewhere);
}
std::shared_ptr<void> HipTextModelRunner::ReserveRequestMemory(
    const TextPromptContext* context) const {
  return image_memory_->Acquire(RequestMemoryClaimFor(context), [this] {
    return ImageHeadroomFor(DeferredRequestBytes());
  });
}

TextRunnerResourceClaim HipSessionClaim(TextRunnerResourceClaim claim,
                                        bool device_snapshots) {
  std::size_t available = 0, total = 0;
  if (hipMemGetInfo(&available, &total) == hipSuccess)
    claim.state_capacity_bytes = available;
  const auto ceiling = device_snapshots && claim.state_capacity_bytes
                           ? available
                           : std::numeric_limits<std::size_t>::max();
  claim.retained_snapshot_capacity_bytes =
      std::min(HostSnapshotBudgetBytes(), ceiling);
  claim.retained_snapshot_ceiling_bytes =
      std::min(HostSnapshotCeilingBytes(), ceiling);
  claim.requires_device_runtime_lock = true;
  return claim;
}

std::unique_ptr<ComponentCacheResources> CreateHipComponentCacheResources(
    std::unique_ptr<cache::Adapter> adapter,
    std::function<std::size_t()> pending_memory) {
  struct Transfers {
    // HIP streams share the capped hardware queues (GPU_MAX_HW_QUEUES); the
    // pool size adds none. 96 lets a disk write keep its 48 read-ahead copies
    // in flight while kReservedTransferStreams stay free for foreground use.
    hip::TransferPool streams{
        96, [](std::size_t retired, std::size_t capacity) {
          // A HIP error quarantines the pair for the rest of the process;
          // once all but the reserved pairs are gone, every cache transfer
          // is declined.
          Logger::Warn("cache", "transfer stream retired after a HIP error (" +
                                    std::to_string(retired) + " of " +
                                    std::to_string(capacity) + " retired)");
        }};
  };
  auto result = std::make_unique<ComponentCacheResources>();
  result->adapter = std::move(adapter);
  auto transfers = std::make_shared<Transfers>();
  result->transfer_batch_size = 16;
  result->owner = transfers;
  result->stream = [transfers]() -> std::unique_ptr<cache::Stream> {
    return transfers->streams.TryAcquire();
  };
  result->reserve_stream =
      [transfers](std::size_t keep_free) -> std::unique_ptr<cache::Stream> {
    return transfers->streams.TryAcquire(keep_free);
  };
  result->snapshot_room = [pending_memory](std::size_t bytes) {
    // A host snapshot pins pages from the device heap that session and
    // scratch allocations draw on: keep its dispatch reserve.
    const auto pending = pending_memory ? pending_memory() : 0;
    const auto host_ceiling = HostSnapshotCeilingBytes();
    std::size_t heap_free = 0, heap_total = 0;
    return host_ceiling > pending && host_ceiling - pending >= bytes &&
           hipMemGetInfo(&heap_free, &heap_total) == hipSuccess &&
           heap_free >= pending &&
           hip::HeapFitsAboveReserve(heap_free - pending, bytes);
  };
  result->snapshot_allocate = [](std::size_t bytes) {
    // Long-term pinned and registered (kept out of compaction), or
    // hipHostMalloc memory when the pin is unavailable. No memset: the
    // snapshot copy writes every byte the writer reads.
    auto allocation = std::make_shared<hip::HostAllocations>();
    void* data = nullptr;
    const auto status =
        allocation->Allocate(&data, bytes, hipHostMallocCoherent);
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    auto owner = std::shared_ptr<void>(std::move(allocation), data);
    return cache::StagingAllocation{std::move(owner),
                                    {static_cast<std::uint8_t*>(data), bytes}};
  };
  result->staging = [](std::size_t bytes) {
    auto allocation = std::make_shared<hip::HostAllocations>();
    void* data = nullptr;
    const auto status =
        allocation->Allocate(&data, bytes, hipHostMallocCoherent);
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    auto owner = std::shared_ptr<void>(std::move(allocation), data);
    std::memset(data, 0, bytes);
    return cache::StagingAllocation{std::move(owner),
                                    {static_cast<std::uint8_t*>(data), bytes}};
  };
  result->copy_observed_rows = [](auto source, auto destination,
                                  cache::Stream& stream) {
    return dynamic_cast<hip::TransferStream&>(stream).Copy(
        destination.data(), source.data(), destination.size(),
        hip::CopyDirection::kDeviceToHost, destination.size());
  };
  return result;
}

}  // namespace gufo::server
