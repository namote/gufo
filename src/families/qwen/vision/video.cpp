#include "src/families/qwen/vision/video.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <tuple>

#include "src/core/media/image_resize.hpp"
#include "src/core/media/video_input.hpp"

namespace gufo::models::qwen::vision {
namespace {
constexpr std::uint32_t kFactor = 32;  // patch 16 x spatial merge 2
constexpr std::uint32_t kTemporal = 2;
constexpr std::uint64_t kMaxFramePixels = 16777216;  // vision encoder bound

// Python's round() and numpy's round: half to even, the default FP mode.
double RoundEven(double value) {
  return std::nearbyint(value);
}
}  // namespace

std::vector<std::uint64_t> SampleFrameIndices(std::uint64_t total,
                                              double source_fps, double fps,
                                              const VideoSampling& sampling) {
  if (total == 0)
    throw std::invalid_argument("video has no frames");
  if (!(source_fps > 0))
    source_fps = sampling.unknown_source_fps;
  if (!(fps > 0))
    fps = sampling.fps;
  const double wanted = static_cast<double>(total) / source_fps * fps;
  // int() truncates; huge requests clamp to max_frames below.
  std::uint64_t count = wanted >= static_cast<double>(sampling.max_frames)
                            ? sampling.max_frames
                            : static_cast<std::uint64_t>(std::max(0.0, wanted));
  count = std::min<std::uint64_t>(
      {std::max<std::uint64_t>(count, sampling.min_frames), sampling.max_frames,
       total});
  std::vector<std::uint64_t> indices(count);
  if (count == 1)
    return indices;
  const double step =
      static_cast<double>(total - 1) / static_cast<double>(count - 1);
  for (std::uint64_t i = 0; i < count; ++i)
    indices[i] = static_cast<std::uint64_t>(
        RoundEven(i + 1 == count ? static_cast<double>(total - 1)
                                 : static_cast<double>(i) * step));
  return indices;
}

std::pair<std::uint32_t, std::uint32_t> VideoFrameSize(
    std::uint32_t frames, std::uint32_t width, std::uint32_t height,
    const VideoSampling& sampling) {
  if (frames < kTemporal)
    throw std::invalid_argument("video needs at least 2 sampled frames");
  if (width == 0 || height == 0)
    throw std::invalid_argument("video frame has no pixels");
  double h = height, w = width;
  if (height < kFactor || width < kFactor) {
    const double scale = std::max(double(kFactor) / h, double(kFactor) / w);
    h = std::trunc(h * scale);
    w = std::trunc(w * scale);
  }
  if (std::max(h, w) / std::min(h, w) > 200)
    throw std::invalid_argument("video aspect ratio must be below 200");
  double h_bar = RoundEven(h / kFactor) * kFactor;
  double w_bar = RoundEven(w / kFactor) * kFactor;
  const double t_bar = std::ceil(double(frames) / kTemporal) * kTemporal;
  if (t_bar * h_bar * w_bar > double(sampling.max_pixels)) {
    const double beta = std::sqrt(t_bar * h * w / double(sampling.max_pixels));
    h_bar = std::max<double>(kFactor, std::floor(h / beta / kFactor) * kFactor);
    w_bar = std::max<double>(kFactor, std::floor(w / beta / kFactor) * kFactor);
  } else if (t_bar * h_bar * w_bar < double(sampling.min_pixels)) {
    const double beta =
        std::sqrt(double(sampling.min_pixels) / (t_bar * h * w));
    h_bar = std::ceil(h * beta / kFactor) * kFactor;
    w_bar = std::ceil(w * beta / kFactor) * kFactor;
  }
  if (h_bar < kFactor || w_bar < kFactor || h_bar * w_bar > kMaxFramePixels)
    throw std::invalid_argument("video frame size exceeds the encoder bound");
  return {static_cast<std::uint32_t>(w_bar), static_cast<std::uint32_t>(h_bar)};
}

std::vector<double> FrameGroupTimestamps(std::span<const std::uint64_t> indices,
                                         double source_fps) {
  if (indices.empty())
    return {};
  std::vector<std::uint64_t> padded(indices.begin(), indices.end());
  if (padded.size() % kTemporal != 0)
    padded.push_back(padded.back());
  std::vector<double> timestamps;
  for (std::size_t i = 0; i < padded.size(); i += kTemporal)
    timestamps.push_back(
        (double(padded[i]) / source_fps + double(padded[i + 1]) / source_fps) /
        2);
  return timestamps;
}

std::string TimestampText(double seconds) {
  char text[64];
  std::snprintf(text, sizeof(text), "<%.1f seconds>", seconds);
  return text;
}

std::size_t PreparedVideo::PixelBytes() const {
  std::size_t bytes = 0;
  // Padding repeats the last frame's shared pixels.
  for (std::size_t i = 0; i < frames.size(); ++i)
    if (i == 0 || frames[i] != frames[i - 1])
      bytes += frames[i]->pixels.capacity();
  return bytes;
}

PreparedVideo PrepareVideo(std::span<const std::uint8_t> bytes, double fps,
                           std::chrono::steady_clock::time_point deadline,
                           const VideoSampling& sampling) {
  PreparedVideo video;
  std::vector<std::uint64_t> indices;
  double source_fps = 0;
  std::uint32_t width = 0, height = 0;
  core::VideoDecodeLimits limits;
  limits.deadline = deadline;
  core::DecodeVideo(
      bytes, limits,
      [&](const core::VideoStreamInfo& info) {
        source_fps = info.fps > 0 ? info.fps : sampling.unknown_source_fps;
        indices = SampleFrameIndices(info.frames, source_fps, fps, sampling);
        std::tie(width, height) =
            VideoFrameSize(static_cast<std::uint32_t>(indices.size()),
                           info.width, info.height, sampling);
        video.frames.resize(indices.size());
        return indices;
      },
      [&](std::size_t index, core::Image&& frame) {
        if (frame.width == width && frame.height == height) {
          video.frames[index] =
              std::make_shared<const core::Image>(std::move(frame));
          return;
        }
        video.frames[index] = std::make_shared<const core::Image>(core::Image{
            width, height,
            core::ResizeRgb(frame.pixels, frame.width, frame.height, width,
                            height, core::ImageFilter::Bicubic)});
      });
  if (video.frames.size() % kTemporal != 0)
    video.frames.push_back(video.frames.back());
  video.timestamps = FrameGroupTimestamps(indices, source_fps);
  return video;
}

std::shared_ptr<const PreparedVideo> VideoCache::Get(
    const std::shared_ptr<const std::vector<std::uint8_t>>& encoded, double fps,
    std::chrono::steady_clock::time_point deadline) {
  if (!encoded)
    throw std::invalid_argument("video input has no encoded bytes");
  const Key key{core::EncodedImageKey(encoded, 0), fps};
  if (auto video = cache_.Find(key))
    return video;
  auto video = std::make_shared<const PreparedVideo>(
      PrepareVideo(*encoded, fps, deadline));
  return cache_.Insert(key, video, video->PixelBytes(), encoded->capacity());
}

}  // namespace gufo::models::qwen::vision
