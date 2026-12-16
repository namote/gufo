#ifndef GUFO_FAMILIES_QWEN_VISION_VIDEO_HPP_
#define GUFO_FAMILIES_QWEN_VISION_VIDEO_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/image.hpp"
#include "src/core/media/image_cache.hpp"

namespace gufo::models::qwen::vision {

inline constexpr std::string_view kVideoPreprocessingVersion =
    "qwen-video-fps-linspace-bicubic-rgb8-v1";

/// The Qwen3-VL video processor of the Qwen3.8 and Qwen4 checkpoints
/// (`video_preprocessor_config.json`: Qwen3VLVideoProcessor with
/// size.shortest_edge 4096 and size.longest_edge 25165824; class defaults
/// fps 2, min_frames 4, max_frames 768). The pixel bounds apply to all
/// sampled frames together, temporal padding included.
struct VideoSampling {
  double fps{2};
  std::uint32_t min_frames{4};
  std::uint32_t max_frames{768};
  std::uint64_t min_pixels{4096};
  std::uint64_t max_pixels{25165824};
  /// Source rate assumed when the container states none.
  double unknown_source_fps{24};
};

/// Presentation-order indices of the sampled frames: `fps` frames per second
/// of the source (the model default when zero), bounded by min/max frames and
/// the stream length, spread uniformly over the stream (linspace, rounded
/// half to even).
[[nodiscard]] std::vector<std::uint64_t> SampleFrameIndices(
    std::uint64_t total_frames, double source_fps, double fps,
    const VideoSampling& sampling = {});

/// The resized frame size (width, height) shared by all `frames` sampled
/// frames of a width x height video: multiples of 32 whose total over the
/// temporally padded frames lies within the pixel bounds.
[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> VideoFrameSize(
    std::uint32_t frames, std::uint32_t width, std::uint32_t height,
    const VideoSampling& sampling = {});

/// One timestamp per temporal pair of sampled frames: the mean time of the
/// pair, the last index repeated to make the count even.
[[nodiscard]] std::vector<double> FrameGroupTimestamps(
    std::span<const std::uint64_t> indices, double source_fps);

/// The text before each frame group, e.g. "<1.5 seconds>".
[[nodiscard]] std::string TimestampText(double seconds);

/// Sampled, resized RGB8 frames of one video, padded to an even count by
/// repeating the last frame, and one timestamp per frame pair.
struct PreparedVideo {
  std::vector<std::shared_ptr<const core::Image>> frames;
  std::vector<double> timestamps;
  [[nodiscard]] std::size_t PixelBytes() const;
};

/// Decode time shared by every video of one prompt.
inline constexpr std::chrono::seconds kVideoDecodeTime{60};

/// Decodes and samples one video. `fps` zero selects the model default.
[[nodiscard]] PreparedVideo PrepareVideo(
    std::span<const std::uint8_t> bytes, double fps,
    std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() + kVideoDecodeTime,
    const VideoSampling& sampling = {});

/// Backend-owned reuse of sampled frames, keyed by the encoded bytes and the
/// requested rate. Multi-turn chats resend the same video every turn.
class VideoCache {
public:
  static constexpr std::size_t kDefaultCapacityBytes = 256 * 1024 * 1024;
  explicit VideoCache(std::size_t capacity_bytes = kDefaultCapacityBytes)
      : cache_(capacity_bytes) {}
  [[nodiscard]] std::shared_ptr<const PreparedVideo> Get(
      const std::shared_ptr<const std::vector<std::uint8_t>>& encoded,
      double fps, std::chrono::steady_clock::time_point deadline);
  [[nodiscard]] core::ImageCacheStats GetStats() const {
    return cache_.Stats();
  }

private:
  struct Key {
    core::EncodedImageKey bytes;
    double fps;
    bool operator==(const Key&) const = default;
  };
  core::ImageResultCache<Key, PreparedVideo> cache_;
};

}  // namespace gufo::models::qwen::vision
#endif
