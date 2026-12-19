#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>

#include "src/core/hip/device_buffer.hpp"

namespace gufo::models::mistral5 {
class CheckpointWeights;
namespace runtime {

struct VisionCancelled : std::runtime_error {
  VisionCancelled()
      : std::runtime_error("Mistral 5: vision encoding cancelled") {}
};

/// Device embeddings omit the delimiters. Positions in the text stream
/// include one delimiter after every row, including the final row.
struct EncodedImage {
  std::size_t first{};
  unsigned cols{}, rows{};
  core::hip::DeviceBuffer<float> features;
};

/// The encoder is shared by the load. The first admitted image materializes
/// its BF16 weights, and serialized encodes need one image's workspace.
class VisionEncoder {
public:
  VisionEncoder(std::unique_ptr<CheckpointWeights> checkpoint,
                unsigned chunk_rows);
  ~VisionEncoder();
  std::size_t PendingBytes() const;
  std::size_t ResidentBytes() const;
  std::size_t ScratchBytes(unsigned cols, unsigned rows) const;
  EncodedImage Encode(std::size_t first, unsigned cols, unsigned rows,
                      std::span<const float> rgb, hipStream_t stream,
                      const std::function<bool()>& cancelled = {});

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

using ImageRows = std::span<const EncodedImage>;
void InsertImages(ImageRows images, std::size_t start, unsigned count,
                  float* embeddings, unsigned hidden, unsigned streams,
                  hipStream_t stream);

}  // namespace runtime
}  // namespace gufo::models::mistral5
