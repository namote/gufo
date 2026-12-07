#pragma once

#include <deque>

#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip/weight_upload.hpp"
#include "src/core/text/capacities.hpp"
#include "src/core/weights/encoding.hpp"
#include "src/core/weights/matrix.hpp"

namespace gufo::core::weights {
struct TensorRef;
}

namespace gufo::hip {

/// The size pass and the upload pass traverse identical allocations. All
/// successful allocations are immediately registered with the owning model.
struct MatrixUpload {
  WeightUpload* file;
  const WeightAllocator* placement;
  std::vector<void*>& allocations;
  std::size_t& bytes;
  std::string* error;
  std::size_t padding;
  bool measure = false;
  bool ok = true;
  core::WeightBudget requested;
  std::uint32_t shard_base = 0, checkpoint_base = 0;

  bool Measuring() const { return measure; }
  void Fail(std::string message);
  hipError_t Allocate(void** pointer, std::size_t size);
  WeightUpload::Source Source(const core::weights::Matrix& t) const;
  void Bind(core::weights::TensorRef& t, std::string_view name,
            std::size_t columns, core::weights::UploadRole role);
  core::weights::DeviceTensor StackRows(
      std::span<const core::weights::Matrix* const> parts,
      core::GgmlType resident);
  core::weights::DeviceTensor PlaceExl3Bank(
      const core::weights::Matrix& t,
      std::deque<std::vector<quant::exl3::DeviceLinear>>& descriptors);
  core::weights::DeviceTensor Place(const core::weights::Matrix& t,
                                    core::GgmlType resident);
};
}  // namespace gufo::hip
