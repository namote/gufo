#ifndef GUFO_CORE_HIP_DEVICE_REGION_HPP_
#define GUFO_CORE_HIP_DEVICE_REGION_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "src/core/hip/device_buffer.hpp"
#include "src/core/mapped_prefetch.hpp"

namespace gufo::core::hip {

/// Prefer a device copy with 16-byte-aligned tensor payloads. A registered
/// read-only mapping still permits loading when the copy cannot be made.
class DeviceRegion {
public:
  DeviceRegion() = default;
  DeviceRegion(const DeviceRegion&) = delete;
  DeviceRegion& operator=(const DeviceRegion&) = delete;
  ~DeviceRegion() { Reset(); }

  bool Initialize(const std::byte* host, std::size_t bytes,
                  std::size_t payload_offset,
                  std::optional<hipStream_t> stream = std::nullopt) {
    Reset();
    host_ = host;
    size_ = bytes;
    PrefaultMappedRange(host, bytes);
    constexpr std::size_t alignment = 16;
    const auto shift = (alignment - payload_offset % alignment) % alignment;
    if (bytes <= std::numeric_limits<std::size_t>::max() - shift &&
        allocation_.Allocate(bytes + shift, nullptr)) {
      device_ = shift ? allocation_.get() + shift : allocation_.get();
      const auto copied =
          stream ? hipMemcpyAsync(device_, host, bytes, hipMemcpyHostToDevice,
                                  *stream)
                 : hipMemcpy(device_, host, bytes, hipMemcpyHostToDevice);
      if (copied == hipSuccess)
        return true;
      allocation_.Reset();
      device_ = nullptr;
    }
    auto* source = const_cast<std::byte*>(host);
    if (hipHostRegister(source, bytes,
                        hipHostRegisterMapped | hipHostRegisterReadOnly) !=
        hipSuccess)
      return false;
    if (hipHostGetDevicePointer(&device_, source, 0) != hipSuccess) {
      (void)hipHostUnregister(source);
      device_ = nullptr;
      return false;
    }
    registered_ = true;
    return true;
  }

  [[nodiscard]] const void* Resolve(const std::byte* pointer) const noexcept {
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    const auto base = reinterpret_cast<std::uintptr_t>(host_);
    if (!device_ || address < base || address - base >= size_)
      return nullptr;
    return static_cast<const std::byte*>(device_) + (address - base);
  }

private:
  void Reset() noexcept {
    allocation_.Reset();
    if (registered_)
      (void)hipHostUnregister(const_cast<std::byte*>(host_));
    registered_ = false;
    device_ = nullptr;
  }

  DeviceBuffer<> allocation_;
  const std::byte* host_{nullptr};
  void* device_{nullptr};
  std::size_t size_{0};
  bool registered_{false};
};

}  // namespace gufo::core::hip
#endif
