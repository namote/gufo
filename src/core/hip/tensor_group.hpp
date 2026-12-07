#ifndef GUFO_CORE_HIP_TENSOR_GROUP_HPP_
#define GUFO_CORE_HIP_TENSOR_GROUP_HPP_

#include "src/core/hip/weight_upload.hpp"
#include "src/core/weight_tensors.hpp"

namespace gufo::hip {

// The caller selects the residency buffer and stream. Adjacent tensors
// occupy exactly their stored byte extents (e.g. packed Q/K/V weights).
template<class Buffer>
Buffer UploadTensorGroup(
    std::initializer_list<const core::weights::Tensor*> tensors,
    std::optional<hipStream_t> stream = std::nullopt) {
  std::size_t bytes = 0;
  for (const auto* tensor : tensors) {
    if (!tensor || tensor->byte_count > SIZE_MAX - bytes)
      throw std::runtime_error("missing tensor or oversized packed weights");
    bytes += tensor->byte_count;
  }
  Buffer result;
  std::string error;
  if (!result.Allocate(bytes, &error))
    throw std::runtime_error(error);
  auto* target = static_cast<std::byte*>(result.data());
  for (const auto* tensor : tensors) {
    const auto status = WeightUpload::CopyHost(target, tensor->data,
                                               tensor->byte_count, stream);
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    target += tensor->byte_count;
  }
  return result;
}

}  // namespace gufo::hip
#endif
