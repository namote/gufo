// HIP virtual-memory backend of ScratchArena (upstream #1251's demand-mapped
// pages, only what the arena needs).

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "src/core/hip/scratch_arena.hpp"
#include "src/core/hip/vmm_pages.hpp"

namespace gufo::hip {
namespace {

TranslationFlush flush_translations;

class VmmPages final : public ScratchArena::Pages {
public:
  explicit VmmPages(int device) : pages_(device) {}

  void* Reserve(std::size_t bytes, std::string* error) override {
    return ReserveVmmAddress(bytes, ScratchArena::kPage,
                             "scratch address reservation", error);
  }

  void Free(void* base, std::size_t bytes) noexcept override {
    FreeVmmAddress(base, bytes);
  }

  bool Map(void* at, std::size_t bytes, std::uint64_t* handle,
           std::string* error) override {
    hipMemGenericAllocationHandle_t pages{};
    if (const auto status = hipMemCreate(&pages, bytes, &pages_.prop, 0);
        status != hipSuccess) {
      (void)hipGetLastError();
      SetVmmError(error, "scratch page allocation", status);
      return false;
    }
    if (const auto status = hipMemMap(at, bytes, 0, pages, 0);
        status != hipSuccess) {
      (void)hipGetLastError();
      (void)hipMemRelease(pages);
      SetVmmError(error, "scratch page map", status);
      return false;
    }
    if (const auto status = hipMemSetAccess(at, bytes, &pages_.access, 1);
        status != hipSuccess) {
      (void)hipGetLastError();
      (void)hipMemUnmap(at, bytes);
      (void)hipMemRelease(pages);
      SetVmmError(error, "scratch page access", status);
      return false;
    }
    *handle =
        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pages));
    return true;
  }

  void Unmap(void* at, std::size_t bytes,
             std::uint64_t handle) noexcept override {
    (void)hipMemUnmap(at, bytes);
    (void)hipMemRelease(reinterpret_cast<hipMemGenericAllocationHandle_t>(
        static_cast<std::uintptr_t>(handle)));
    (void)hipGetLastError();
  }

  bool FlushTranslations() noexcept override {
    return FlushDeviceTranslations();
  }

private:
  VmmPageProperties pages_;
};

}  // namespace

bool FlushDeviceTranslations() noexcept {
  // Nothing launched before the remap may still be running on the old
  // translations once this returns.
  (void)hipDeviceSynchronize();
  (void)hipGetLastError();
  return flush_translations();
}

std::unique_ptr<ScratchArena::Pages> VmmScratchPages(int device,
                                                     std::string* reason) {
  if (auto why = VmmPagesRefusal(device, ScratchArena::kPage); !why.empty()) {
    if (reason)
      *reason = std::move(why);
    return nullptr;
  }
  return std::make_unique<VmmPages>(device);
}

}  // namespace gufo::hip
