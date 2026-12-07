#ifndef GUFO_CORE_HIP_WEIGHT_UPLOAD_HPP_
#define GUFO_CORE_HIP_WEIGHT_UPLOAD_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/device_buffer.hpp"

namespace gufo::hip {

/// Bounded disk-to-device pipeline. Copy queues a tensor without waiting for
/// its upload; destinations must remain alive until Finish or destruction.
/// The mapped GGUF payloads are never touched.
class WeightUpload {
public:
  static std::unique_ptr<WeightUpload> Create(
      std::span<const core::GgufMappedRegion> shards, std::string* error);
  ~WeightUpload();
  WeightUpload(const WeightUpload&) = delete;
  WeightUpload& operator=(const WeightUpload&) = delete;

  bool Copy(std::uint32_t shard, std::uint64_t offset, std::size_t size,
            void* device, std::string* error);
  /// Copy() of the bytes at `source`, a pointer into one of the shards'
  /// mappings, resolved without reading its pages.
  bool CopyMapped(const void* source, std::size_t size, void* device,
                  std::string* error);
  /// Row source from a checked file range or a host buffer. A null pipeline
  /// selects the host buffer, including converted tensors and memory images.
  struct Source {
    const void* data;
    WeightUpload* file = nullptr;
    std::uint32_t shard = 0;
    std::uint64_t offset = 0;
  };
  /// Register read-only weights and resolve the device alias. On failure
  /// the registration is released before returning.
  static hipError_t RegisterReadOnly(void* source, std::size_t bytes,
                                     void** device);

  /// A stream queues the copy; omitting it completes the copy before returning.
  static hipError_t CopyHost(void* destination, const void* source,
                             std::size_t bytes,
                             std::optional<hipStream_t> stream = std::nullopt);

  static bool Put(Source source, std::size_t bytes, void* destination,
                  std::string* error);
  static bool PutRows(Source source, core::GgmlType stored,
                      core::GgmlType resident, std::size_t rows,
                      std::size_t columns, void* destination,
                      std::string* error, std::size_t destination_stride = 0);

  /// Load a contiguous tensor using the caller's staging budget, stream and
  /// device.
  static bool LoadStaged(const std::filesystem::path& path,
                         std::uint64_t offset, std::uint64_t bytes, int device,
                         hipStream_t stream, std::span<std::byte> staging,
                         const std::function<bool()>& cancelled,
                         core::hip::DeviceBuffer<>& destination,
                         std::string* error);

  /// Waits for every queued copy, including on failure.
  bool Finish(std::string* error);

private:
  struct State;
  WeightUpload();
  std::unique_ptr<State> state_;
};

}  // namespace gufo::hip

#endif
