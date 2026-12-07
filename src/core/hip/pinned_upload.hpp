#ifndef GUFO_CORE_HIP_PINNED_UPLOAD_HPP_
#define GUFO_CORE_HIP_PINNED_UPLOAD_HPP_

#include "src/core/hip/host_allocations.hpp"

namespace gufo::hip {

// One slot drains each copy before returning. Multiple slots queue copies on
// the caller's stream, with an event guarding reuse of each pinned buffer.
class PinnedUpload {
public:
  enum class Pin { kLongTerm, kHip };
  PinnedUpload(hipStream_t stream, std::size_t bytes, std::size_t slots = 1,
               Pin pin = Pin::kLongTerm);
  ~PinnedUpload();
  PinnedUpload(const PinnedUpload&) = delete;
  PinnedUpload& operator=(const PinnedUpload&) = delete;

  void Copy(void* destination, const void* source, std::size_t bytes);

private:
  struct Slot {
    void* host{};
    hipEvent_t done{};
  };
  void Release() noexcept;
  hipStream_t stream_;
  std::size_t capacity_;
  std::vector<Slot> slots_;
  Pin pin_;
  HostAllocations allocations_;
};

}  // namespace gufo::hip
#endif
