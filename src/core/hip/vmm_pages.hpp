#ifndef GUFO_CORE_HIP_VMM_PAGES_HPP_
#define GUFO_CORE_HIP_VMM_PAGES_HPP_

// HIP virtual-memory building blocks shared by the scratch arena's VMM pages
// (scratch_arena_vmm.cpp) and the extension session-state backend
// (src/ext/session_state_hip.cpp).

#include <hip/hip_runtime.h>

#include <cstddef>
#include <mutex>
#include <string>

namespace gufo::hip {

/// Pinned device-page properties and read-write access on `device`.
struct VmmPageProperties {
  explicit VmmPageProperties(int device);
  hipMemAllocationProp prop{};
  hipMemAccessDesc access{};
};

/// Empty when `device` supports virtual memory management with a minimum
/// allocation granularity that divides `page_bytes`; otherwise why not
/// (`vmm_query_failed:<error>`, `vmm_unsupported`,
/// `vmm_granularity_failed:<error>` or `vmm_granularity_<bytes>`).
[[nodiscard]] std::string VmmPagesRefusal(int device, std::size_t page_bytes);

/// Sets `*error` (when not null) to "<what>: <HIP error string>".
void SetVmmError(std::string* error, const char* what, hipError_t status);

/// Reserves `bytes` of device address space aligned to `alignment`. Null on
/// failure, with `*error` "<what>: <HIP error>".
[[nodiscard]] void* ReserveVmmAddress(std::size_t bytes, std::size_t alignment,
                                      const char* what, std::string* error);

/// Frees a reservation of ReserveVmmAddress, clearing any HIP error.
void FreeVmmAddress(void* base, std::size_t bytes) noexcept;

/// Flushes the process's device translations after a remap: freeing the
/// block the previous flush allocated, then allocating the next one. Large
/// enough that the HIP runtime takes it from the driver, whose map and free
/// of it flush (upstream #1308, #1429; on gfx1151 100 of 100 remapped
/// addresses new after it, quiet or beside another busy process,
/// 0.07-0.22 ms). A 64 KiB block comes from the runtime's sub-allocator and
/// flushes nothing. Each owner keeps its own instance and block.
class TranslationFlush {
public:
  static constexpr std::size_t kBlockBytes = std::size_t{4} << 20;
  /// Whether a free or an allocation reached the driver.
  [[nodiscard]] bool operator()() noexcept;

private:
  std::mutex mutex_;
  void* held_block_{nullptr};
};

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_VMM_PAGES_HPP_
