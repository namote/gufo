#pragma once

#include <map>

#include "src/core/hip/weight_upload.hpp"

namespace gufo::hip {

/// File-backed regions or individually prepared tensors, addressed by their
/// original host addresses. Views of a packed tensor resolve to the same copy.
class ResidentWeights {
public:
  ResidentWeights() = default;
  ~ResidentWeights();
  ResidentWeights(const ResidentWeights&) = delete;
  ResidentWeights& operator=(const ResidentWeights&) = delete;
  ResidentWeights(ResidentWeights&& other) noexcept {
    regions_.swap(other.regions_);
  }

  bool MapShards(const core::GgufReader& reader, std::string* error);
  struct Prepared {
    const void* data;
    core::GgmlType stored, resident;
    std::size_t rows, columns;
  };
  void UploadTensors(const core::GgufReader& reader,
                     std::span<const Prepared> prepared);
  void* Allocate(const void* host, std::size_t bytes);
  const void* Resolve(const void* host, std::size_t bytes,
                      std::size_t* available = nullptr) const noexcept;
  std::size_t size() const { return regions_.size(); }
  std::size_t bytes() const noexcept;

private:
  struct Region {
    void* device{};
    void* registered_host{};
    std::size_t bytes{};
  };
  std::map<std::uintptr_t, Region> regions_;
};
}  // namespace gufo::hip
