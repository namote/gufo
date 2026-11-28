#include "src/models/inkling2/tests/cache/memfd_pages.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace gufo::models::inkling2::testing {
namespace {

constexpr std::size_t kPage = mem::kPageBytes;

std::uintptr_t Key(const void* p) {
  return reinterpret_cast<std::uintptr_t>(p) / kPage * kPage;
}

}  // namespace

MemfdPages::MemfdPages(bool demand, std::size_t max_pages)
    : demand_(demand), max_pages_(max_pages) {
  if (!demand_)
    return;
  fd_ = ::memfd_create("inkling2-state-pages", 0);
  if (fd_ < 0 || ::ftruncate(fd_, static_cast<off_t>(max_pages_ * kPage)) != 0)
    throw std::runtime_error("memfd page backend unavailable");
}

MemfdPages::~MemfdPages() {
  if (fd_ >= 0)
    ::close(fd_);
}

void* MemfdPages::AllocateZeroed(std::size_t bytes, std::string* error) {
  void* p = std::calloc(1, bytes ? bytes : 1);
  if (p == nullptr && error)
    *error = "host allocation failed";
  return p;
}

void MemfdPages::FreeAllocation(void* data, std::size_t) noexcept {
  std::free(data);
}

void* MemfdPages::Reserve(std::size_t bytes, std::string* error) {
  // Over-reserve to align to kPage, as the device reservation does.
  void* p = ::mmap(nullptr, bytes + kPage, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) {
    if (error)
      *error = "address reservation failed";
    return nullptr;
  }
  auto at = reinterpret_cast<std::uintptr_t>(p);
  const auto aligned = (at + kPage - 1) / kPage * kPage;
  if (aligned > at)
    ::munmap(p, aligned - at);
  const auto tail = at + bytes + kPage - (aligned + bytes);
  if (tail)
    ::munmap(reinterpret_cast<void*>(aligned + bytes), tail);
  return reinterpret_cast<void*>(aligned);
}

void MemfdPages::Unreserve(void* base, std::size_t bytes) noexcept {
  const std::lock_guard lock(mutex_);
  for (std::size_t o = 0; o < bytes; o += kPage) {
    const auto k = Key(static_cast<std::byte*>(base) + o);
    if (mapped_.count(k)) {
      ++errors;  // the state code unmaps before it gives address space back
      mapped_.erase(k);
    }
    dirty_.insert(k);
    stale_.erase(k);
  }
  ::munmap(base, bytes);
}

std::uint64_t MemfdPages::CreatePage(std::string* error) {
  if (fail_create.exchange(false)) {
    if (error)
      *error = "injected page allocation failure";
    return 0;
  }
  const std::lock_guard lock(mutex_);
  std::size_t index;
  if (!free_.empty()) {
    index = free_.back();
    free_.pop_back();
  } else if (next_ < max_pages_) {
    index = next_++;
  } else {
    if (error)
      *error = "memfd pages exhausted";
    return 0;
  }
  // A page holds garbage until cleared, as a fresh device page may.
  void* p = ::mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED, fd_,
                   static_cast<off_t>(index * kPage));
  if (p != MAP_FAILED) {
    std::memset(p, 0xA5, kPage);
    ::munmap(p, kPage);
  }
  ++created;
  return index + 1;
}

void MemfdPages::ReleasePage(std::uint64_t page) noexcept {
  const std::lock_guard lock(mutex_);
  const std::size_t index = page - 1;
  (void)::fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                    static_cast<off_t>(index * kPage), kPage);
  free_.push_back(index);
  ++released;
}

bool MemfdPages::Map(void* at, std::uint64_t page, std::string* error) {
  const std::lock_guard lock(mutex_);
  const auto k = Key(at);
  if (mapped_.count(k)) {
    ++errors;
    if (error)
      *error = "address already mapped";
    return false;
  }
  void* p = ::mmap(at, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                   fd_, static_cast<off_t>((page - 1) * kPage));
  if (p == MAP_FAILED) {
    if (error)
      *error = "memfd map failed";
    return false;
  }
  mapped_.insert(k);
  if (dirty_.count(k))
    stale_.insert(k);
  ++maps;
  return true;
}

void MemfdPages::Unmap(void* at) noexcept {
  const std::lock_guard lock(mutex_);
  const auto k = Key(at);
  if (!mapped_.erase(k))
    ++errors;
  ::mmap(at, kPage, PROT_NONE,
         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
  dirty_.insert(k);
  stale_.erase(k);
  ++unmaps;
}

bool MemfdPages::Stale(const void* at, std::size_t bytes) const {
  if (stale_.empty() || bytes == 0)
    return false;
  const auto first = Key(at);
  const auto last = Key(static_cast<const std::byte*>(at) + bytes - 1);
  for (auto k = first; k <= last; k += kPage)
    if (stale_.count(k))
      return true;
  return false;
}

void MemfdPages::CheckAccess(const void* at, std::size_t bytes) {
  const std::lock_guard lock(mutex_);
  if (Stale(at, bytes))
    ++violations;
}

bool MemfdPages::Clear(void* at, std::size_t bytes) {
  CheckAccess(at, bytes);
  std::memset(at, 0, bytes);
  return true;
}

bool MemfdPages::CopyToDevice(void* destination, const void* source,
                              std::size_t bytes) {
  CheckAccess(destination, bytes);
  CheckAccess(source, bytes);
  std::memmove(destination, source, bytes);
  return true;
}

bool MemfdPages::CopyToHost(void* destination, const void* source,
                            std::size_t bytes) {
  CheckAccess(source, bytes);
  std::memmove(destination, source, bytes);
  return true;
}

bool MemfdPages::FlushTranslations() noexcept {
  if (fail_flush)
    return false;
  const std::lock_guard lock(mutex_);
  ++flushes;
  dirty_.clear();
  stale_.clear();
  return true;
}

std::size_t MemfdPages::live_pages() const {
  const std::lock_guard lock(mutex_);
  return next_ - free_.size();
}

}  // namespace gufo::models::inkling2::testing
