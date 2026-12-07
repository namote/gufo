#pragma once

#include "src/core/hip/weight_upload.hpp"
#include "src/core/quant/exl3/weight_storage.hpp"
#include "src/core/weights/tensor_ref.hpp"

namespace gufo::hip {

class PinnedUpload;

// The trellis and both scale vectors start on separate 256-byte boundaries.
std::size_t Exl3AlignedBytes(std::size_t bytes);
std::size_t Exl3LinearBytes(const quant::exl3::DeviceLinear& view);
bool PutExl3Linear(const core::weights::Exl3HostLinear& host,
                   WeightUpload* file, std::uint32_t shard_base,
                   std::byte* slab, quant::exl3::DeviceLinear& resident,
                   std::string* error, PinnedUpload* pinned = nullptr);
// Publish the rebound tensor references after the complete placement succeeds.
std::shared_ptr<quant::exl3::OwnedWeightStorage> UploadPackedProjections(
    std::span<core::weights::TensorRef* const> refs, std::string_view model,
    std::string* error);
}  // namespace gufo::hip
