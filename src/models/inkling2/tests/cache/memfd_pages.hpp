// A host PageBackend for the CPU tests: pages are 2 MiB pieces of one memfd,
// mapped with MAP_FIXED, so a page really has two addresses (its park and a
// session address) and copy-on-write, retention and restore-by-mapping are
// checked on real bytes.
//
// It also models the device's stale translations (session_state.hpp): an
// address that lost a mapping is dirty until FlushTranslations(), and memory
// mapped at a dirty address is "stale" until then. Touching a stale address
// (Clear, a copy, or a fake-engine write through CheckWrite) counts a
// violation: on the GPU it would reach the old page.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "src/ext/session_state.hpp"

namespace gufo::models::inkling2::testing {

class MemfdPages final : public mem::PageBackend {
public:
  /// `demand` false: whole allocations only (no virtual memory).
  explicit MemfdPages(bool demand = true, std::size_t max_pages = 1 << 15);
  ~MemfdPages() override;

  bool demand() const noexcept override { return demand_; }
  void* AllocateZeroed(std::size_t bytes, std::string* error) override;
  void FreeAllocation(void* data, std::size_t bytes) noexcept override;
  void* Reserve(std::size_t bytes, std::string* error) override;
  void Unreserve(void* base, std::size_t bytes) noexcept override;
  std::uint64_t CreatePage(std::string* error) override;
  void ReleasePage(std::uint64_t page) noexcept override;
  bool Map(void* at, std::uint64_t page, std::string* error) override;
  void Unmap(void* at) noexcept override;
  bool Clear(void* at, std::size_t bytes) override;
  bool CopyToDevice(void* destination, const void* source,
                    std::size_t bytes) override;
  bool CopyToHost(void* destination, const void* source,
                  std::size_t bytes) override;
  void Drain() noexcept override { ++drains; }
  bool FlushTranslations() noexcept override;

  /// A model write or read through [at, at + bytes): counts a violation
  /// when it touches a stale address.
  void CheckAccess(const void* at, std::size_t bytes);

  std::atomic<std::uint64_t> drains{0}, flushes{0}, maps{0}, unmaps{0},
      created{0}, released{0}, violations{0}, errors{0};
  /// The next CreatePage fails (as hipMemCreate out of memory).
  std::atomic<bool> fail_create{false};
  /// FlushTranslations fails while set.
  std::atomic<bool> fail_flush{false};
  [[nodiscard]] std::size_t live_pages() const;

private:
  [[nodiscard]] bool Stale(const void* at, std::size_t bytes) const;

  bool demand_;
  std::size_t max_pages_;
  int fd_{-1};
  mutable std::mutex mutex_;
  std::vector<std::size_t> free_;  // page indices
  std::size_t next_{0};
  std::set<std::uintptr_t> mapped_, dirty_, stale_;
};

}  // namespace gufo::models::inkling2::testing
