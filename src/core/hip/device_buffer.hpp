#ifndef GUFO_CORE_HIP_DEVICE_BUFFER_HPP_
#define GUFO_CORE_HIP_DEVICE_BUFFER_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace gufo::core::hip {

enum class FreeError { kCheckOnResize, kIgnore };
enum class EmptyAllocation { kSkip, kAllocate };

/// Move-only device storage. Counts are in elements; Alias borrows a byte span
/// and never frees it. The status-returning path is for nonthrowing callers.
template<class Element = std::byte,
         FreeError free_error = FreeError::kCheckOnResize,
         void (*report_cleanup)(hipError_t) noexcept = nullptr>
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count,
                        EmptyAllocation empty = EmptyAllocation::kSkip) {
    AllocateElements(count, empty);
  }
  ~DeviceBuffer() { Reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept { Swap(other); }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      DeviceBuffer moved(std::move(other));
      Swap(moved);
    }
    return *this;
  }

  void Reset() noexcept {
    const auto status = Free();
    if constexpr (report_cleanup != nullptr)
      report_cleanup(status);
    Forget();
  }

  void Reset(std::size_t count) {
    if constexpr (free_error == FreeError::kCheckOnResize) {
      const auto status = Free();
      if (status != hipSuccess)
        throw std::runtime_error(std::string("hipFree: ") +
                                 hipGetErrorString(status));
      Forget();
    } else {
      Reset();
    }
    AllocateElements(count, EmptyAllocation::kSkip);
  }

  bool Allocate(std::size_t bytes, std::string* error,
                const char* operation = "hipMalloc") {
    Reset();
    const auto status = bytes ? Reserve(bytes) : hipSuccess;
    if (status == hipSuccess)
      return true;
    if (error)
      *error = std::string(operation) + ": " + hipGetErrorString(status);
    return false;
  }

  void Alias(void* data, std::size_t bytes) noexcept {
    Reset();
    data_ = data;
    bytes_ = bytes;
  }
  static DeviceBuffer Adopt(void* ptr, std::size_t bytes) noexcept {
    DeviceBuffer buffer;
    buffer.data_ = ptr;
    buffer.bytes_ = bytes;
    buffer.owned_ = true;
    return buffer;
  }
  [[nodiscard]] Element* get() const noexcept { return As<Element>(); }
  template<class T>
  [[nodiscard]] T* As() const noexcept {
    return static_cast<T*>(data_);
  }
  [[nodiscard]] void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] std::size_t size() const noexcept {
    return bytes_ / sizeof(Element);
  }

private:
  void Swap(DeviceBuffer& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(bytes_, other.bytes_);
    std::swap(owned_, other.owned_);
  }
  hipError_t Free() noexcept {
    return owned_ && data_ ? hipFree(data_) : hipSuccess;
  }
  void Forget() noexcept {
    data_ = nullptr;
    bytes_ = 0;
    owned_ = false;
  }
  hipError_t Reserve(std::size_t bytes) {
    void* ptr = nullptr;
    const auto status = hipMalloc(&ptr, bytes);
    if (status == hipSuccess) {
      data_ = ptr;
      bytes_ = bytes;
      owned_ = true;
    }
    return status;
  }
  void AllocateElements(std::size_t count, EmptyAllocation empty) {
    if (!count && empty == EmptyAllocation::kSkip)
      return;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(Element))
      throw std::overflow_error("HIP buffer size overflow");
    const auto status = Reserve(count * sizeof(Element));
    if (status != hipSuccess)
      throw std::runtime_error(std::string("hipMalloc: ") +
                               hipGetErrorString(status));
  }
  void* data_{nullptr};
  std::size_t bytes_{0};
  bool owned_{false};
};

}  // namespace gufo::core::hip
#endif
