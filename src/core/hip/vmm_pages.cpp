#include "src/core/hip/vmm_pages.hpp"

#include <string>

namespace gufo::hip {

VmmPageProperties::VmmPageProperties(int device) {
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  access.location = prop.location;
  access.flags = hipMemAccessFlagsProtReadWrite;
}

std::string VmmPagesRefusal(int device, std::size_t page_bytes) {
  int supported = 0;
  if (const auto status = hipDeviceGetAttribute(
          &supported, hipDeviceAttributeVirtualMemoryManagementSupported,
          device);
      status != hipSuccess) {
    (void)hipGetLastError();
    return std::string("vmm_query_failed:") + hipGetErrorName(status);
  }
  if (!supported)
    return "vmm_unsupported";
  const VmmPageProperties pages(device);
  std::size_t granularity = 0;
  if (const auto status = hipMemGetAllocationGranularity(
          &granularity, &pages.prop, hipMemAllocationGranularityMinimum);
      status != hipSuccess) {
    (void)hipGetLastError();
    return std::string("vmm_granularity_failed:") + hipGetErrorName(status);
  }
  if (granularity == 0 || page_bytes % granularity != 0)
    return "vmm_granularity_" + std::to_string(granularity);
  return {};
}

void SetVmmError(std::string* error, const char* what, hipError_t status) {
  if (error)
    *error = std::string(what) + ": " + hipGetErrorString(status);
}

void* ReserveVmmAddress(std::size_t bytes, std::size_t alignment,
                        const char* what, std::string* error) {
  void* base = nullptr;
  if (const auto status =
          hipMemAddressReserve(&base, bytes, alignment, nullptr, 0);
      status != hipSuccess) {
    (void)hipGetLastError();
    SetVmmError(error, what, status);
    return nullptr;
  }
  return base;
}

void FreeVmmAddress(void* base, std::size_t bytes) noexcept {
  (void)hipMemAddressFree(base, bytes);
  (void)hipGetLastError();
}

bool TranslationFlush::operator()() noexcept {
  const std::lock_guard lock(mutex_);
  bool flushed = false;
  if (held_block_ != nullptr) {
    flushed = hipFree(held_block_) == hipSuccess;
    (void)hipGetLastError();
    // A block that could not be freed stays held: no second one.
    if (flushed)
      held_block_ = nullptr;
  }
  if (held_block_ == nullptr) {
    // Allocating flushes as well, and gives the next flush its block.
    if (hipMalloc(&held_block_, kBlockBytes) == hipSuccess)
      flushed = true;
    else
      held_block_ = nullptr;
    (void)hipGetLastError();
  }
  return flushed;
}

}  // namespace gufo::hip
