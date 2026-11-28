// HIP backend of session state memory. The virtual-memory calls are the ones
// src/core/hip/scratch_arena_vmm.cpp already uses on gfx1151 (ROCm 10.1); the
// translation flush is upstream Gufo's src/core/hip/remap_barrier_device.cpp
// (MIT, gufo-org/gufo 71440da3).
#include "src/ext/session_state_hip.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>

#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip/snapshot_copy.hpp"

namespace gufo::mem {
namespace {

void SetError(std::string* error, const char* what, hipError_t status) {
  if (error)
    *error = std::string(what) + ": " + hipGetErrorString(status);
}

// Large enough that the HIP runtime takes it from the driver: allocating or
// freeing it flushes the process's device translations (upstream #1308,
// measured on gfx1151: 100 of 100 remapped addresses new, quiet or beside
// another process).
constexpr std::size_t kFlushBlockBytes = std::size_t{4} << 20;
std::mutex flush_mutex;
void* held_block = nullptr;

class Gate {
public:
  explicit Gate(std::shared_mutex* gate) {
    if (gate != nullptr)
      lock_.emplace(*gate);
  }

private:
  std::optional<std::shared_lock<std::shared_mutex>> lock_;
};

class HipPageBackend final : public PageBackend {
public:
  HipPageBackend(int device, bool demand, std::shared_mutex* gate)
      : demand_(demand), gate_(gate) {
    prop_.type = hipMemAllocationTypePinned;
    prop_.location.type = hipMemLocationTypeDevice;
    prop_.location.id = device;
    access_.location = prop_.location;
    access_.flags = hipMemAccessFlagsProtReadWrite;
  }

  bool demand() const noexcept override { return demand_; }

  void* AllocateZeroed(std::size_t bytes, std::string* error) override {
    const Gate gate(gate_);
    void* p = nullptr;
    if (const auto status = hip::AllocateDevice(&p, bytes);
        status != hipSuccess || p == nullptr) {
      (void)hipGetLastError();
      SetError(error, "session state allocation", status);
      return nullptr;
    }
    if (const auto status = hipMemsetAsync(p, 0, bytes, nullptr);
        status != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess) {
      (void)hipGetLastError();
      (void)hipFree(p);
      SetError(error, "session state clear", status);
      return nullptr;
    }
    return p;
  }

  void FreeAllocation(void* data, std::size_t) noexcept override {
    const Gate gate(gate_);
    (void)hipFree(data);
    (void)hipGetLastError();
  }

  void* Reserve(std::size_t bytes, std::string* error) override {
    const Gate gate(gate_);
    void* base = nullptr;
    if (const auto status =
            hipMemAddressReserve(&base, bytes, kPageBytes, nullptr, 0);
        status != hipSuccess) {
      (void)hipGetLastError();
      SetError(error, "state address reservation", status);
      return nullptr;
    }
    return base;
  }

  void Unreserve(void* base, std::size_t bytes) noexcept override {
    const Gate gate(gate_);
    (void)hipMemAddressFree(base, bytes);
    (void)hipGetLastError();
  }

  std::uint64_t CreatePage(std::string* error) override {
    const Gate gate(gate_);
    hipMemGenericAllocationHandle_t page{};
    if (const auto status = hipMemCreate(&page, kPageBytes, &prop_, 0);
        status != hipSuccess) {
      (void)hipGetLastError();
      SetError(error, "state page allocation", status);
      return 0;
    }
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(page));
  }

  void ReleasePage(std::uint64_t page) noexcept override {
    const Gate gate(gate_);
    (void)hipMemRelease(reinterpret_cast<hipMemGenericAllocationHandle_t>(
        static_cast<std::uintptr_t>(page)));
    (void)hipGetLastError();
  }

  bool Map(void* at, std::uint64_t page, std::string* error) override {
    const Gate gate(gate_);
    const auto handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(
        static_cast<std::uintptr_t>(page));
    if (const auto status = hipMemMap(at, kPageBytes, 0, handle, 0);
        status != hipSuccess) {
      (void)hipGetLastError();
      SetError(error, "state page map", status);
      return false;
    }
    if (const auto status = hipMemSetAccess(at, kPageBytes, &access_, 1);
        status != hipSuccess) {
      (void)hipGetLastError();
      (void)hipMemUnmap(at, kPageBytes);
      (void)hipGetLastError();
      SetError(error, "state page access", status);
      return false;
    }
    return true;
  }

  void Unmap(void* at) noexcept override {
    const Gate gate(gate_);
    (void)hipMemUnmap(at, kPageBytes);
    (void)hipGetLastError();
  }

  bool Clear(void* at, std::size_t bytes) override {
    const Gate gate(gate_);
    const bool ok = hipMemsetAsync(at, 0, bytes, nullptr) == hipSuccess &&
                    hipStreamSynchronize(nullptr) == hipSuccess;
    if (!ok)
      (void)hipGetLastError();
    return ok;
  }

  bool CopyToDevice(void* destination, const void* source,
                    std::size_t bytes) override {
    const Gate gate(gate_);
    // The snapshot copy splits host ranges at registration boundaries and
    // takes device sources (park addresses) as they are.
    const hipError_t submitted =
        hip::CopySnapshotToDevice(destination, source, bytes, nullptr);
    const hipError_t settled = hipStreamSynchronize(nullptr);
    const bool ok = submitted == hipSuccess && settled == hipSuccess;
    if (!ok)
      (void)hipGetLastError();
    return ok;
  }

  bool CopyToHost(void* destination, const void* source,
                  std::size_t bytes) override {
    const Gate gate(gate_);
    const hipError_t submitted =
        hip::CopySnapshotToHost(destination, source, bytes, nullptr);
    const hipError_t settled = hipStreamSynchronize(nullptr);
    const bool ok = submitted == hipSuccess && settled == hipSuccess;
    if (!ok)
      (void)hipGetLastError();
    return ok;
  }

  void Drain() noexcept override {
    const Gate gate(gate_);
    (void)hipDeviceSynchronize();
    (void)hipGetLastError();
  }

  bool FlushTranslations() noexcept override {
    const Gate gate(gate_);
    const std::lock_guard lock(flush_mutex);
    bool flushed = false;
    if (held_block != nullptr) {
      flushed = hipFree(held_block) == hipSuccess;
      (void)hipGetLastError();
      // A block that could not be freed stays held: no second one.
      if (flushed)
        held_block = nullptr;
    }
    if (held_block == nullptr) {
      // Allocating flushes as well, and gives the next flush its block.
      if (hipMalloc(&held_block, kFlushBlockBytes) == hipSuccess)
        flushed = true;
      else
        held_block = nullptr;
      (void)hipGetLastError();
    }
    return flushed;
  }

private:
  bool demand_;
  std::shared_mutex* gate_;
  hipMemAllocationProp prop_{};
  hipMemAccessDesc access_{};
};

}  // namespace

bool DemandMappingSupported(int device, std::string* reason) {
  const auto refuse = [&](std::string why) {
    if (reason)
      *reason = std::move(why);
    return false;
  };
  int supported = 0;
  if (const auto status = hipDeviceGetAttribute(
          &supported, hipDeviceAttributeVirtualMemoryManagementSupported,
          device);
      status != hipSuccess) {
    (void)hipGetLastError();
    return refuse(std::string("vmm_query_failed:") + hipGetErrorName(status));
  }
  if (!supported)
    return refuse("vmm_unsupported");
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  std::size_t granularity = 0;
  if (const auto status = hipMemGetAllocationGranularity(
          &granularity, &prop, hipMemAllocationGranularityMinimum);
      status != hipSuccess) {
    (void)hipGetLastError();
    return refuse(std::string("vmm_granularity_failed:") +
                  hipGetErrorName(status));
  }
  if (granularity == 0 || kPageBytes % granularity != 0)
    return refuse("vmm_granularity_" + std::to_string(granularity));
  return true;
}

std::unique_ptr<PageBackend> CreateHipPageBackend(int device, bool demand,
                                                  std::shared_mutex* gate,
                                                  std::string* reason) {
  if (demand && !DemandMappingSupported(device, reason))
    demand = false;
  return std::make_unique<HipPageBackend>(device, demand, gate);
}

}  // namespace gufo::mem
