#include <algorithm>
#include <cstdint>
#include <limits>

#include "src/core/hip/snapshot_copy.hpp"

namespace gufo::hip {
namespace {
__global__ void CopyAlignedSnapshot(unsigned char* destination,
                                    const unsigned char* source,
                                    std::size_t bytes,
                                    std::size_t destination_pitch,
                                    std::size_t source_pitch) {
  destination += blockIdx.x * destination_pitch;
  source += blockIdx.x * source_pitch;
  const auto thread = std::size_t{blockIdx.y} * blockDim.x + threadIdx.x;
  const auto stride = std::size_t{gridDim.y} * blockDim.x;
  for (auto i = thread; i < bytes / sizeof(uint4); i += stride)
    reinterpret_cast<uint4*>(destination)[i] =
        reinterpret_cast<const uint4*>(source)[i];
  for (auto i = bytes / sizeof(uint4) * sizeof(uint4) + thread; i < bytes;
       i += stride)
    destination[i] = source[i];
}
bool Aligned(const void* pointer) {
  return (reinterpret_cast<std::uintptr_t>(pointer) & 15) == 0;
}
hipError_t CopyRows(void* destination, std::size_t destination_pitch,
                    const void* source, std::size_t source_pitch,
                    std::size_t bytes, std::size_t rows, hipStream_t stream) {
  const auto blocks = std::min<std::size_t>(160, (bytes - 1) / 4096 + 1);
  CopyAlignedSnapshot<<<dim3(rows, blocks), 256, 0, stream>>>(
      static_cast<unsigned char*>(destination),
      static_cast<const unsigned char*>(source), bytes, destination_pitch,
      source_pitch);
  return hipGetLastError();
}
// Device alias of `host + offset` equals `mapped + offset`.
bool AliasFollows(const unsigned char* host, const unsigned char* mapped,
                  std::size_t offset) {
  void* alias{};
  if (hipHostGetDevicePointer(&alias, const_cast<unsigned char*>(host) + offset,
                              0) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return alias == mapped + offset;
}
// Bytes from `host` whose device alias continues `mapped`. Adjacent host
// registrations need not have adjacent aliases (Windows maps each one on its
// own), so a host-contiguous range can leave its first mapping.
std::size_t ContiguousAlias(const unsigned char* host,
                            const unsigned char* mapped, std::size_t bytes) {
  if (AliasFollows(host, mapped, bytes - 1))
    return bytes;
  // Registrations are page granular: find the first page that does not follow.
  // The page holding the last byte does not; the one holding `host` does.
  constexpr std::size_t page = 4096;
  const auto base = reinterpret_cast<std::uintptr_t>(host);
  auto good = base / page + 1, bad = (base + bytes - 1) / page;
  while (good < bad) {
    const auto middle = good + (bad - good) / 2;
    if (AliasFollows(host, mapped, middle * page - base))
      good = middle + 1;
    else
      bad = middle;
  }
  return bad * page - base;
}
// Bytes from `host` inside the registration that holds it. hipMemcpyAsync
// rejects a host range spanning two registrations even when their aliases are
// adjacent, as on Linux, where each alias equals its host address.
std::size_t RegisteredBytes(const unsigned char* host, std::size_t bytes) {
  void* start{};
  std::size_t size{};
  auto* pointer = const_cast<unsigned char*>(host);
  if (hipPointerGetAttribute(&start, HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                             pointer) != hipSuccess ||
      hipPointerGetAttribute(&size, HIP_POINTER_ATTRIBUTE_RANGE_SIZE,
                             pointer) != hipSuccess) {
    (void)hipGetLastError();
    return bytes;
  }
  const auto* first = static_cast<const unsigned char*>(start);
  return host >= first && host < first + size
             ? std::min<std::size_t>(bytes, first + size - host)
             : bytes;
}
hipError_t CopySnapshot(void* destination, const void* source,
                        std::size_t bytes, hipStream_t stream, bool download) {
  if (bytes && destination && source) {
    auto* host =
        static_cast<const unsigned char*>(download ? destination : source);
    void* mapped{};
    const auto status =
        hipHostGetDevicePointer(&mapped, const_cast<unsigned char*>(host), 0);
    // Restore joins host-adjacent chunks, which may come from separate
    // registrations. Neither the alias kernel nor hipMemcpyAsync may cross one.
    if (status == hipSuccess && mapped) {
      const auto first =
          ContiguousAlias(host, static_cast<const unsigned char*>(mapped),
                          RegisteredBytes(host, bytes));
      if (first < bytes) {
        auto* d = static_cast<unsigned char*>(destination);
        auto* s = static_cast<const unsigned char*>(source);
        if (const auto error = CopySnapshot(d, s, first, stream, download);
            error != hipSuccess)
          return error;
        return CopySnapshot(d + first, s + first, bytes - first, stream,
                            download);
      }
    }
    if (status == hipSuccess && mapped && bytes >= 4096 &&
        Aligned(destination) && Aligned(source) && Aligned(mapped)) {
      return CopyRows(download ? mapped : destination, 0,
                      download ? source : mapped, 0, bytes, 1, stream);
    }
    if (status != hipSuccess) {
      if (status != hipErrorInvalidValue)
        return status;
      // Ordinary host vectors are not registered; preserve their established
      // HIP behavior without leaving the rejected alias query sticky.
      (void)hipGetLastError();
    }
  }
  return hipMemcpyAsync(destination, source, bytes,
                        download ? hipMemcpyDeviceToHost : hipMemcpyDefault,
                        stream);
}
}  // namespace

hipError_t CopyDeviceRows(void* destination, std::size_t destination_pitch,
                          const void* source, std::size_t source_pitch,
                          std::size_t bytes, std::size_t rows,
                          hipStream_t stream) {
  if (bytes == 0 || rows == 0)
    return hipSuccess;
  if (!destination || !source || bytes > destination_pitch ||
      bytes > source_pitch)
    return hipErrorInvalidValue;
  if (rows <= std::numeric_limits<int>::max() && Aligned(destination) &&
      Aligned(source) && ((destination_pitch | source_pitch) & 15) == 0) {
    return CopyRows(destination, destination_pitch, source, source_pitch, bytes,
                    rows, stream);
  }
  return hipMemcpy2DAsync(destination, destination_pitch, source, source_pitch,
                          bytes, rows, hipMemcpyDeviceToDevice, stream);
}

hipError_t CopySnapshotToHost(void* destination, const void* source,
                              std::size_t bytes, hipStream_t stream) {
  return CopySnapshot(destination, source, bytes, stream, true);
}

hipError_t CopySnapshotToDevice(void* destination, const void* source,
                                std::size_t bytes, hipStream_t stream) {
  return CopySnapshot(destination, source, bytes, stream, false);
}

}  // namespace gufo::hip
