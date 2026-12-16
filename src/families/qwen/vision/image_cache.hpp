#ifndef GUFO_MODELS_QWEN_VISION_IMAGE_CACHE_HPP_
#define GUFO_MODELS_QWEN_VISION_IMAGE_CACHE_HPP_

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

#include "src/core/chat/message.hpp"
#include "src/core/image.hpp"
#include "src/core/media/image_cache.hpp"
#include "src/families/qwen/vision/video.hpp"

namespace gufo::models::qwen::vision {

inline constexpr std::string_view kImagePreprocessingVersion =
    "qwen38-image-bicubic-rgb8-bf16-v1";

/// Backend-owned CPU preprocessing reuse, independent of continuation state.
/// Only the encoded bytes and the image detail affect the RGB pixels. The
/// encoder identity still participates in each prompt's continuation identity.
/// The budget counts retained RGB and encoded vector capacity; entry metadata
/// is bounded too because every resized image contains at least 65536 pixels.
/// Eviction drops cache ownership; in-flight prompts keep their immutable
/// pixels alive.
class ImageCache {
public:
  static constexpr std::size_t kDefaultCapacityBytes = 128 * 1024 * 1024;
  explicit ImageCache(std::size_t capacity_bytes = kDefaultCapacityBytes)
      : cache_(capacity_bytes) {}

  using Stats = core::ImageCacheStats;

  [[nodiscard]] std::shared_ptr<const core::Image> Get(
      const std::shared_ptr<const std::vector<std::uint8_t>>& encoded,
      tokenization::ChatMessage::ImageDetail detail);
  [[nodiscard]] Stats GetStats() const { return cache_.Stats(); }
  /// Sampled video frames, under their own byte budget.
  [[nodiscard]] std::shared_ptr<const PreparedVideo> GetVideo(
      const std::shared_ptr<const std::vector<std::uint8_t>>& encoded,
      double fps, std::chrono::steady_clock::time_point deadline) {
    return video_.Get(encoded, fps, deadline);
  }
  [[nodiscard]] Stats GetVideoStats() const { return video_.GetStats(); }

private:
  core::ImageResultCache<core::EncodedImageKey, core::Image> cache_;
  VideoCache video_;
};

}  // namespace gufo::models::qwen::vision
#endif
