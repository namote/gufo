// HIP backend of session state memory. The virtual-memory helpers are the
// ones src/core/hip/scratch_arena_vmm.cpp uses on gfx1151 (ROCm 10.1,
// src/core/hip/vmm_pages.hpp); the translation flush is upstream Gufo's
// src/core/hip/remap_barrier_device.cpp (MIT, gufo-org/gufo 71440da3).
#include "src/ext/session_state_hip.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>

#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip/snapshot_copy.hpp"
#include "src/core/hip/vmm_pages.hpp"

namespace gufo::mem {
namespace {

using hip::SetVmmError;

hip::TranslationFlush flush_translations;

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
      : demand_(demand), gate_(gate), pages_(device) {}

  bool demand() const noexcept override { return demand_; }

  void* AllocateZeroed(std::size_t bytes, std::string* error) override {
    const Gate gate(gate_);
    void* p = nullptr;
    if (const auto status = hip::AllocateDevice(&p, bytes);
        status != hipSuccess || p == nullptr) {
      (void)hipGetLastError();
      SetVmmError(error, "session state allocation", status);
      return nullptr;
    }
    if (const auto status = hipMemsetAsync(p, 0, bytes, nullptr);
        status != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess) {
      (void)hipGetLastError();
      (void)hipFree(p);
      SetVmmError(error, "session state clear", status);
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
    return hip::ReserveVmmAddress(bytes, kPageBytes,
                                  "state address reservation", error);
  }

  void Unreserve(void* base, std::size_t bytes) noexcept override {
    const Gate gate(gate_);
    hip::FreeVmmAddress(base, bytes);
  }

  std::uint64_t CreatePage(std::string* error) override {
    const Gate gate(gate_);
    hipMemGenericAllocationHandle_t page{};
    if (const auto status = hipMemCreate(&page, kPageBytes, &pages_.prop, 0);
        status != hipSuccess) {
      (void)hipGetLastError();
      SetVmmError(error, "state page allocation", status);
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
      SetVmmError(error, "state page map", status);
      return false;
    }
    if (const auto status = hipMemSetAccess(at, kPageBytes, &pages_.access, 1);
        status != hipSuccess) {
      (void)hipGetLastError();
      (void)hipMemUnmap(at, kPageBytes);
      (void)hipGetLastError();
      SetVmmError(error, "state page access", status);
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
    return flush_translations();
  }

private:
  bool demand_;
  std::shared_mutex* gate_;
  hip::VmmPageProperties pages_;
};

}  // namespace

bool DemandMappingSupported(int device, std::string* reason) {
  if (auto why = hip::VmmPagesRefusal(device, kPageBytes); !why.empty()) {
    if (reason)
      *reason = std::move(why);
    return false;
  }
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
