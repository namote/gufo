#include "src/core/hip/transfer_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include "src/core/hip/host_allocations.hpp"

using namespace gufo;
using Result = cache::TransferResult;
namespace {
std::atomic<std::size_t> allocations{};
std::atomic<std::size_t> max_piece{};
bool fail_copy{}, fail_record{}, fail_query{}, fail_wait{};
int copies_before_failure{};
thread_local bool fail_stream_new{}, observe_allocation_cleanup{};
std::atomic<unsigned> allocation_cleanup_drains{};
}  // namespace
void* operator new(std::size_t size) {
  if (fail_stream_new && size == sizeof(hip::TransferStream)) {
    fail_stream_new = false;
    throw std::bad_alloc();
  }
  if (void* memory = std::malloc(size ? size : 1))
    return memory;
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept {
  std::free(memory);
}
void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}
// Observe the actual HIP allocation/creation entry points, not just a counter
// maintained by the implementation. Host bookkeeping is permitted on requests.
extern "C" {
hipError_t __real_hipHostMalloc(void**, std::size_t, unsigned);
hipError_t __wrap_hipHostMalloc(void** p, std::size_t n, unsigned flags) {
  ++allocations;
  return __real_hipHostMalloc(p, n, flags);
}
hipError_t __real_hipMalloc(void**, std::size_t);
hipError_t __wrap_hipMalloc(void** p, std::size_t n) {
  ++allocations;
  return __real_hipMalloc(p, n);
}
hipError_t __real_hipHostRegister(void*, std::size_t, unsigned);
hipError_t __wrap_hipHostRegister(void* p, std::size_t n, unsigned flags) {
  ++allocations;
  return __real_hipHostRegister(p, n, flags);
}
hipError_t __real_hipMallocManaged(void**, std::size_t, unsigned);
hipError_t __wrap_hipMallocManaged(void** p, std::size_t n, unsigned flags) {
  ++allocations;
  return __real_hipMallocManaged(p, n, flags);
}
hipError_t __real_hipStreamCreateWithFlags(hipStream_t*, unsigned);
hipError_t __wrap_hipStreamCreateWithFlags(hipStream_t* p, unsigned flags) {
  ++allocations;
  return __real_hipStreamCreateWithFlags(p, flags);
}
hipError_t __real_hipEventCreateWithFlags(hipEvent_t*, unsigned);
hipError_t __wrap_hipEventCreateWithFlags(hipEvent_t* p, unsigned flags) {
  ++allocations;
  return __real_hipEventCreateWithFlags(p, flags);
}
hipError_t __real_hipMemcpyAsync(void*, const void*, std::size_t, hipMemcpyKind,
                                 hipStream_t);
hipError_t __wrap_hipMemcpyAsync(void* dst, const void* src, std::size_t n,
                                 hipMemcpyKind kind, hipStream_t stream) {
  max_piece = std::max(max_piece.load(), n);
  if (fail_copy && copies_before_failure-- == 0)
    return hipErrorInvalidValue;
  return __real_hipMemcpyAsync(dst, src, n, kind, stream);
}
hipError_t __real_hipEventRecord(hipEvent_t, hipStream_t);
hipError_t __wrap_hipEventRecord(hipEvent_t event, hipStream_t stream) {
  return fail_record ? hipErrorInvalidValue
                     : __real_hipEventRecord(event, stream);
}
hipError_t __real_hipEventQuery(hipEvent_t);
hipError_t __wrap_hipEventQuery(hipEvent_t event) {
  return fail_query ? hipErrorInvalidValue : __real_hipEventQuery(event);
}
hipError_t __real_hipEventSynchronize(hipEvent_t);
hipError_t __wrap_hipEventSynchronize(hipEvent_t event) {
  return fail_wait ? hipErrorInvalidValue : __real_hipEventSynchronize(event);
}
hipError_t __real_hipStreamSynchronize(hipStream_t);
hipError_t __wrap_hipStreamSynchronize(hipStream_t stream) {
  if (observe_allocation_cleanup)
    ++allocation_cleanup_drains;
  return __real_hipStreamSynchronize(stream);
}
}

namespace {
template<typename Exception, typename F>
void Throws(F action) {
  bool caught = false;
  try {
    action();
  } catch (const Exception&) {
    caught = true;
  }
  assert(caught);
}
constexpr std::size_t block_bytes = 64 << 10;
void Transfers() {
  hip::HostAllocations host;
  std::byte *src{}, *dst{};
  assert(host.Allocate(&src, block_bytes) == hipSuccess);
  assert(host.Allocate(&dst, block_bytes) == hipSuccess);
  const std::span source(src, block_bytes), destination(dst, block_bytes);
  void* device{};
  assert(hipMalloc(&device, block_bytes) == hipSuccess);
  hip::TransferPool pool(2);
  const auto before = allocations.load();
  auto first = pool.TryAcquire();
  auto second = pool.TryAcquire();
  assert(first && second && first->Native() != second->Native());
  assert(!pool.TryAcquire());
  std::fill(source.begin(), source.end(), std::byte{0x5a});
  std::fill(destination.begin(), destination.end(), std::byte{0x33});
  // Unaligned endpoints, several pieces, and a partial last piece with guards.
  constexpr std::size_t n = block_bytes - 3;
  constexpr std::size_t piece = 4093;
  max_piece = 0;
  auto up = first->Copy(static_cast<std::byte*>(device) + 1, source.data() + 1,
                        n, hip::CopyDirection::kHostToDevice, piece);
  assert(up.Wait() == Result::kSucceeded && up.Ready());
  assert(up.Wait() == Result::kSucceeded);
  Throws<std::logic_error>([&] { (void)first->Complete(); });
  auto down =
      second->Copy(destination.data() + 1, static_cast<std::byte*>(device) + 1,
                   n, hip::CopyDirection::kDeviceToHost, piece);
  assert(down.Wait() == Result::kSucceeded);
  assert(max_piece <= piece);
  assert(destination[0] == std::byte{0x33});
  assert(destination[block_bytes - 1] == std::byte{0x33});
  assert(destination[block_bytes - 2] == std::byte{0x33});
  assert(std::memcmp(source.data() + 1, destination.data() + 1, n) == 0);
  first.reset();
  second.reset();
  // A waited completion still owns its event until destruction/replacement.
  assert(!pool.TryAcquire());
  {
    hip::TransferPool another(1);
    auto stream = another.TryAcquire();
    auto empty =
        stream->Copy(nullptr, nullptr, 0, hip::CopyDirection::kDeviceToHost, 1);
    assert(empty.Wait() == Result::kSucceeded);
  }
  assert(allocations == before + 2);  // only the explicitly created other pool
  assert(hipFree(device) == hipSuccess);
}
void GatherRetainedRows() {
  hip::HostAllocations host;
  std::byte* output{};
  assert(host.Allocate(&output, block_bytes) == hipSuccess);
  std::byte* device{};
  assert(hipMalloc(&device, block_bytes) == hipSuccess);
  assert(hipMemset(device, 1, 64) == hipSuccess);
  assert(hipMemset(device + 64, 2, 16) == hipSuccess);
  assert(hipDeviceSynchronize() == hipSuccess);
  using View = cache::Stream::DeviceView;
  const View rows[] = {{device + 64, 16}, {device, 64}};
  const std::span out(output, 80);
  hip::TransferPool pool(1);
  {
    auto stream = pool.TryAcquire();
    auto read = stream->Gather(rows, out);
    assert(read && read->Wait() == Result::kSucceeded);
    for (std::size_t i = 0; i < out.size(); ++i)
      assert(out[i] == (i < 16 ? std::byte{2} : std::byte{1}));
    Throws<std::logic_error>([&] { (void)stream->Complete(); });
  }
  {
    auto stream = pool.TryAcquire();
    std::fill(out.begin(), out.end(), std::byte{0});
    fail_copy = true;
    copies_before_failure = 1;
    Throws<std::runtime_error>([&] { (void)stream->Gather(rows, out); });
    fail_copy = false;
    // The first transfer already drained and no third lease can reuse a
    // stream whose second submission failed.
    assert(out[0] == std::byte{2} && out[16] == std::byte{0});
  }
  assert(pool.RetiredSlots() == 1 && !pool.TryAcquire());
  assert(hipFree(device) == hipSuccess);
}
void BoundTransfers() {
  struct Owner {
    hipStream_t stream{};
    bool& destroyed;
    explicit Owner(bool& destroyed) : destroyed(destroyed) {
      assert(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) ==
             hipSuccess);
    }
    ~Owner() {
      assert(hipStreamDestroy(stream) == hipSuccess);
      destroyed = true;
    }
  };
  for (const bool record_failure : {false, true}) {
    bool destroyed = false;
    auto owner = std::make_shared<Owner>(destroyed);
    std::size_t reported = 0;
    hip::TransferPool pool(1, [&](std::size_t retired, std::size_t capacity) {
      assert(retired == 1 && capacity == 1);
      ++reported;
    });
    auto stream = pool.TryAcquire();
    stream->BindTo(owner->stream, owner);
    assert(stream->Native() == owner->stream);
    Throws<std::logic_error>([&] { stream->BindTo(owner->stream, owner); });
    std::atomic<bool> ran{false};
    assert(hipLaunchHostFunc(
               stream->Native(),
               [](void* value) {
                 static_cast<std::atomic<bool>*>(value)->store(true);
               },
               &ran) == hipSuccess);
    owner.reset();
    assert(!destroyed);
    if (record_failure) {
      fail_record = true;
      Throws<std::runtime_error>([&] { (void)stream->Complete(); });
      fail_record = false;
      assert(ran && !destroyed);
      stream.reset();
      assert(destroyed && !pool.TryAcquire());
      // A failed pair retires once, with a report and a count.
      assert(reported == 1 && pool.RetiredSlots() == 1 && pool.Capacity() == 1);
    } else {
      std::optional<cache::Completion> done(stream->Complete());
      assert(done->Wait() == Result::kSucceeded && ran);
      stream.reset();
      assert(!destroyed && !pool.TryAcquire());
      done.reset();
      assert(destroyed && pool.TryAcquire());
      assert(reported == 0 && pool.RetiredSlots() == 0);
    }
  }
  bool destroyed = false;
  auto owner = std::make_shared<Owner>(destroyed);
  hip::TransferPool pool(1);
  auto stream = pool.TryAcquire();
  Throws<std::invalid_argument>([&] { stream->BindTo(nullptr, owner); });
  (void)stream->Native();
  Throws<std::logic_error>([&] { stream->BindTo(owner->stream, owner); });
}
void LifetimeAndFailures() {
  std::optional<cache::Completion> completion;
  {
    hip::TransferPool pool(1);
    auto stream = pool.TryAcquire();
    Throws<std::invalid_argument>([&] {
      (void)stream->Copy(nullptr, nullptr, 0, hip::CopyDirection::kDeviceToHost,
                         0);
    });
    completion.emplace(stream->Complete());
    stream.reset();
    assert(!pool.TryAcquire());
  }
  assert(completion->Wait() == Result::kSucceeded);
  completion.reset();
  for (int failure = 0; failure < 3; ++failure) {
    hip::TransferPool pool(1);
    auto stream = pool.TryAcquire();
    if (failure == 0) {
      fail_record = true;
      Throws<std::runtime_error>([&] { (void)stream->Complete(); });
      fail_record = false;
    } else {
      completion.emplace(stream->Complete());
      if (failure == 1) {
        fail_query = true;
        assert(!completion->Ready());
        fail_query = false;
      } else {
        fail_wait = true;
      }
      assert(completion->Wait() == Result::kFailed);
      fail_wait = false;
      assert(completion->Wait() == Result::kFailed);
      completion.reset();
    }
    assert(stream->Synchronize() == Result::kFailed);
    stream.reset();
    assert(!pool.TryAcquire());
  }
  // A failure after one real queued copy drains before throwing.
  void* device{};
  void* host{};
  assert(hipMalloc(&device, 8192) == hipSuccess);
  assert(hipHostMalloc(&host, 8192, hipHostMallocCoherent) == hipSuccess);
  std::memset(host, 0x71, 8192);
  hip::TransferPool pool(1);
  auto stream = pool.TryAcquire();
  fail_copy = true;
  copies_before_failure = 1;
  Throws<std::runtime_error>([&] {
    (void)stream->Copy(device, host, 8192, hip::CopyDirection::kHostToDevice,
                       4096);
  });
  fail_copy = false;
  std::vector<std::byte> actual(4096);
  assert(hipMemcpy(actual.data(), device, actual.size(),
                   hipMemcpyDeviceToHost) == hipSuccess);
  assert(std::all_of(actual.begin(), actual.end(),
                     [](std::byte b) { return b == std::byte{0x71}; }));
  stream.reset();
  assert(!pool.TryAcquire());
  assert(hipHostFree(host) == hipSuccess);
  assert(hipFree(device) == hipSuccess);
  // Successful completion destruction gives the pair back for reuse.
  hip::TransferPool reusable(1);
  for (int i = 0; i < 10; ++i) {
    auto lease = reusable.TryAcquire();
    assert(lease);
    auto done = lease->Complete();
  }
}
void PendingStreams() {
  hip::TransferPool pool(2);
  auto blocked = pool.TryAcquire();
  auto peer = pool.TryAcquire();
  std::atomic<bool> release{};
  assert(hipLaunchHostFunc(
             blocked->Native(),
             [](void* data) {
               auto& gate = *static_cast<std::atomic<bool>*>(data);
               while (!gate.load())
                 std::this_thread::yield();
             },
             &release) == hipSuccess);
  auto pending = blocked->Complete();
  assert(!pending.Ready());
  assert(!pool.TryAcquire());
  // FIFO on the blocked stream must not hold up the independent peer.
  auto ready = peer->Complete();
  assert(ready.Wait() == Result::kSucceeded);
  assert(!pending.Ready());
  release = true;
  assert(pending.Wait() == Result::kSucceeded);
}
void AcquireAllocationFailure() {
  hip::TransferPool pool(1);
  fail_stream_new = true;
  observe_allocation_cleanup = true;
  Throws<std::bad_alloc>([&] { (void)pool.TryAcquire(); });
  observe_allocation_cleanup = false;
  assert(!fail_stream_new);
  // An unclaimed lease cannot touch HIP or release a slot: after unlocking,
  // that slot might already belong to another borrower. This failed on the
  // original implementation before a second thread was even required.
  assert(allocation_cleanup_drains == 0);
  auto first = pool.TryAcquire();
  assert(first && !pool.TryAcquire());
  first.reset();
  assert(pool.TryAcquire());
}
}  // namespace

int main() {
  hipDeviceProp_t properties{};
  assert(hipGetDeviceProperties(&properties, 0) == hipSuccess);
  assert(std::strncmp(properties.gcnArchName, "gfx1151", 7) == 0);
  Transfers();
  GatherRetainedRows();
  BoundTransfers();
  LifetimeAndFailures();
  PendingStreams();
  AcquireAllocationFailure();
  std::puts("PASS: bounded transfers, leases and failure drains");
}
