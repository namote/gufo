#include "src/core/hip/resident_weights.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "src/core/hip/pinned_upload.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/core/platform/pages.hpp"
#include "src/core/platform/prefault.hpp"
#include "src/core/text/capacities.hpp"
#include "src/core/weights/reencode.hpp"

namespace gufo::hip {
namespace {
hipError_t RegisterClone(const core::GgufMappedRegion& source, void*& device,
                         void*& registered, bool& source_was_read) {
  void* host_copy =
      platform::CloneMappedWeightsToAnonymousPages(source.data, source.size);
  if (host_copy == nullptr)
    return hipErrorOutOfMemory;
  source_was_read = true;
  const auto unmap = [&](void* pointer) {
    platform::ReleaseCommittedPages(pointer, source.size);
  };
  std::unique_ptr<void, decltype(unmap)> owned_copy(host_copy, unmap);
  void* device_data = nullptr;
  const auto status =
      WeightUpload::RegisterReadOnly(host_copy, source.size, &device_data);
  if (status != hipSuccess)
    return status;

  device = device_data;
  registered = owned_copy.release();
  return hipSuccess;
}
/// Streams one region from the read-only mapping through a pinned staging
/// buffer. Fallback for sources WeightUpload cannot read, such as in-memory
/// images without a file.
void CopyMemoryImage(const core::GgufMappedRegion& source, void* device) {
  platform::PrefaultMappedRange(source.data, source.size);
  PinnedUpload upload(nullptr, std::min<std::size_t>(16ULL << 20, source.size),
                      1, PinnedUpload::Pin::kHip);
  upload.Copy(device, source.data, source.size);
}

}  // namespace

ResidentWeights::~ResidentWeights() {
  for (const auto& [address, r] : regions_) {
    if (r.registered_host) {
      (void)hipHostUnregister(r.registered_host);
      platform::ReleaseCommittedPages(r.registered_host, r.bytes);
    } else if (r.device) {
      (void)hipFree(r.device);
    }
  }
}

void* ResidentWeights::Allocate(const void* host, std::size_t bytes) {
  auto [it, inserted] =
      regions_.try_emplace(reinterpret_cast<std::uintptr_t>(host));
  if (!inserted)
    throw std::invalid_argument("duplicate weight storage");
  auto& region = it->second;
  const auto status = hipMalloc(&region.device, bytes);
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
  region.bytes = bytes;
  return region.device;
}

bool ResidentWeights::MapShards(const core::GgufReader& reader,
                                std::string* error) try {
  const auto sources = reader.GetMappedRegions();
  if (sources.empty())
    throw std::runtime_error("GGUF reader has no mapped weight regions");
  std::vector<std::size_t> pending;
  for (std::size_t i = 0; i < sources.size(); ++i) {
    const auto& src = sources[i];
    const bool from_file = src.file_descriptor != platform::kInvalidFile;
    bool read = false;
    auto [it, inserted] =
        regions_.try_emplace(reinterpret_cast<std::uintptr_t>(src.data));
    if (!inserted)
      throw std::invalid_argument("duplicate GGUF region");
    auto& r = it->second;
    r.bytes = src.size;
    if (from_file &&
        RegisterClone(src, r.device, r.registered_host, read) == hipSuccess)
      continue;
    auto status = hipMalloc(&r.device, src.size);
    if (status == hipSuccess) {
      if (from_file && !read)
        pending.push_back(i);
      else
        CopyMemoryImage(src, r.device);
    }
    if (status != hipSuccess)
      throw std::runtime_error("cannot place shard " + std::to_string(i) +
                               ": " + hipGetErrorString(status));
  }
  if (!pending.empty()) {
    auto file = WeightUpload::Create(sources, nullptr);
    for (auto i : pending) {
      const auto& src = sources[i];
      void* dst =
          regions_.at(reinterpret_cast<std::uintptr_t>(src.data)).device;
      if (file) {
        if (!file->Copy(static_cast<std::uint32_t>(i), 0, src.size, dst, error))
          return false;
      } else {
        CopyMemoryImage(src, dst);
      }
    }
    if (file && !file->Finish(error))
      return false;
  }
  return true;
} catch (const std::exception& e) {
  if (error)
    *error = e.what();
  return false;
}

void ResidentWeights::UploadTensors(const core::GgufReader& reader,
                                    std::span<const Prepared> prepared) {
  std::string error;
  auto file = WeightUpload::Create(reader.GetMappedRegions(), &error);
  if (!file)
    throw std::runtime_error(error);
  for (const auto& t : prepared) {
    const auto stride = core::weights::UploadedRowBytes(t.resident, t.columns);
    if (!stride || t.rows > SIZE_MAX / stride)
      throw std::runtime_error("invalid prepared weight shape");
    void* dst = Allocate(t.data, t.rows * stride);
    if (!WeightUpload::PutRows({t.data}, t.stored, t.resident, t.rows,
                               t.columns, dst, &error))
      throw std::runtime_error(error);
  }
  for (const auto& tensor : reader.GetTensors()) {
    if (!tensor.size_bytes ||
        regions_.contains(reinterpret_cast<std::uintptr_t>(tensor.data)))
      continue;
    auto* dst = Allocate(tensor.data, tensor.size_bytes);
    if (!file->CopyMapped(tensor.data, tensor.size_bytes, dst, &error))
      throw std::runtime_error(error);
  }
  if (!file->Finish(&error))
    throw std::runtime_error(error);
}

const void* ResidentWeights::Resolve(const void* host, std::size_t bytes,
                                     std::size_t* available) const noexcept {
  const auto address = reinterpret_cast<std::uintptr_t>(host);
  auto it = regions_.upper_bound(address);
  if (it == regions_.begin())
    return nullptr;
  --it;
  const auto offset = address - it->first;
  const auto& r = it->second;
  if (offset >= r.bytes || bytes > r.bytes - offset)
    return nullptr;
  if (available)
    *available = r.bytes - offset;
  return static_cast<const std::byte*>(r.device) + offset;
}

std::size_t ResidentWeights::bytes() const noexcept {
  core::WeightBudget total;
  for (const auto& [_, region] : regions_)
    total.Add(region.bytes);
  return total.bytes;
}
}  // namespace gufo::hip
