// Reuse of images across requests: a conversation sends its images again with
// every turn, and a prompt the prefix cache cannot serve encodes them again.
// Both stages are deterministic, so a reused result is the one a new decode
// or encode would produce, byte for byte.
#pragma once

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <vector>

#include "src/core/media/image_cache.hpp"
#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/vision/vision_image.hpp"

namespace gufo::models::inkling2 {

using ImageDigest = std::array<std::uint8_t, 32>;

/// An uploaded image after decoding (and the low-detail shrink): its RGB
/// pixels and the SHA-256 of its size and pixels.
struct DecodedImage {
  core::Image image;
  ImageDigest digest{};
};

/// The encoder's output for one image: device [count][2304] floats.
struct ImageRows {
  float* device = nullptr;
  std::size_t count = 0;
  ImageRows() = default;
  ImageRows(const ImageRows&) = delete;
  ImageRows& operator=(const ImageRows&) = delete;
  ~ImageRows() {
    if (device != nullptr) {
      // As the other device calls outside the engine mutex: no graph capture
      // may be open.
      const std::shared_lock<std::shared_mutex> gate(CaptureGate());
      (void)hipFree(device);
    }
  }
  [[nodiscard]] std::size_t bytes() const {
    return count * 2304 * sizeof(float);
  }
};

/// Two least-recently-used stores with byte budgets. Eviction drops only the
/// cache's reference: a prompt still using an entry keeps it alive.
class ImageCache {
public:
  /// Decoded pixels (host memory) and encoder rows (device memory).
  static constexpr std::size_t kDecodedBytes = std::size_t{128} << 20;
  static constexpr std::size_t kRowsBytes = std::size_t{256} << 20;

  /// The decoded image of `bytes` at `low` detail, from the cache or from
  /// `decode`. Entries are matched on the exact bytes.
  [[nodiscard]] std::shared_ptr<const DecodedImage> Decoded(
      const std::shared_ptr<const std::vector<std::uint8_t>>& bytes, bool low,
      const std::function<std::shared_ptr<const DecodedImage>()>& decode) {
    const core::EncodedImageKey key(bytes, low);
    if (auto cached = decoded_.Find(key))
      return cached;
    auto image = decode();
    return decoded_.Insert(key, image, image->image.pixels.size(),
                           bytes->size());
  }

  [[nodiscard]] std::shared_ptr<const ImageRows> FindRows(
      const ImageDigest& digest) {
    return rows_.Find(digest);
  }

  void PutRows(const ImageDigest& digest,
               std::shared_ptr<const ImageRows> rows) {
    rows_.Insert(digest, rows, rows->bytes());
  }

private:
  core::ImageResultCache<core::EncodedImageKey, DecodedImage> decoded_{
      kDecodedBytes};
  core::ImageResultCache<ImageDigest, ImageRows> rows_{kRowsBytes};
};

}  // namespace gufo::models::inkling2
