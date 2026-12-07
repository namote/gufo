#ifndef GUFO_MODELS_MINIMAX_H3_WEIGHT_UPLOAD_HPP_
#define GUFO_MODELS_MINIMAX_H3_WEIGHT_UPLOAD_HPP_

#include "src/core/hip/weight_upload.hpp"
#include "src/models/minimax_h3/runtime.hpp"

namespace gufo::minimax_h3 {

inline bool LoadTensor(const ModelInventory& inventory,
                       const TensorDescriptor& descriptor, int device,
                       hipStream_t stream, void* staging,
                       std::size_t staging_bytes,
                       const CancellationToken* cancellation,
                       core::hip::DeviceBuffer<>* output, std::string* error) {
  return gufo::hip::WeightUpload::LoadStaged(
      inventory.model_root() / descriptor.shard, descriptor.file_offset,
      descriptor.payload_bytes, device, stream,
      {static_cast<std::byte*>(staging), staging_bytes},
      [cancellation] { return cancellation && cancellation->IsCancelled(); },
      *output, error);
}

}  // namespace gufo::minimax_h3
#endif
