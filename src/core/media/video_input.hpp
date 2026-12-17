#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "src/core/image.hpp"

namespace gufo::core {

/// The decoded video stream as a whole: its displayed frame size, its exact
/// frame count (one per demuxed packet of the stream) and its average frame
/// rate, zero when the container does not state one.
struct VideoStreamInfo {
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint64_t frames{0};
  double fps{0};
};

struct VideoDecodeLimits {
  /// Every frame is decoded at its native size before any resize.
  std::uint64_t max_frame_pixels{kMaxImagePixels};
  /// Checked between demuxed packets; decoding stops with an error after it.
  std::chrono::steady_clock::time_point deadline{
      std::chrono::steady_clock::now() + std::chrono::seconds(60)};
  /// Checked with the deadline; true stops decoding with an error (the
  /// request that wanted the frames is gone).
  std::function<bool()> cancelled;
};

/// Chooses the presentation-order frame indices to keep, strictly
/// increasing and below `info.frames`.
using VideoFrameSelector =
    std::function<std::vector<std::uint64_t>(const VideoStreamInfo&)>;
/// Receives the n-th selected frame as packed RGB8 at the native size.
using VideoFrameSink = std::function<void(std::size_t, Image&&)>;

/// Decodes the best video stream of an MP4/MOV, Matroska/WebM container
/// (H.264, HEVC, VP8, VP9 or AV1). Audio and every other stream are
/// discarded unread by the demuxer, never decoded. Decoding stops after the
/// last selected frame. A stream that decodes fewer frames than it holds
/// packets repeats its last decoded frame for the missing indices (frames a
/// decoder drops mid-stream, e.g. open-GOP leading frames, shift later ones).
/// Frames are returned upright: a container display rotation by quarter turns
/// is applied (mirroring is not).
void DecodeVideo(std::span<const std::uint8_t> bytes,
                 const VideoDecodeLimits& limits,
                 const VideoFrameSelector& select, const VideoFrameSink& sink);

}  // namespace gufo::core
