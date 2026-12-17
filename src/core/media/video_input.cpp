#include "src/core/media/video_input.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/display.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libavutil/mem.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace gufo::core {
namespace {

// Container and decoder allow-lists bound the parsed attack surface to the
// formats video chat clients send.
constexpr const char* kFormats = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm";
constexpr const char* kDecoders = "h264,hevc,vp8,vp9,libvpx-vp9,av1,libdav1d";
constexpr int kIoBuffer = 64 * 1024;

[[noreturn]] void Fail(const std::string& message, int code = 0) {
  if (code < 0) {
    char text[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, text, sizeof(text));
    throw std::invalid_argument("video input: " + message + ": " + text);
  }
  throw std::invalid_argument("video input: " + message);
}

struct Memory {
  std::span<const std::uint8_t> bytes;
  std::size_t position{0};
};

int Read(void* opaque, std::uint8_t* buffer, int size) {
  auto& memory = *static_cast<Memory*>(opaque);
  const auto left = memory.bytes.size() - memory.position;
  if (left == 0)
    return AVERROR_EOF;
  const auto count =
      std::min<std::size_t>(left, static_cast<std::size_t>(size));
  std::memcpy(buffer, memory.bytes.data() + memory.position, count);
  memory.position += count;
  return static_cast<int>(count);
}

std::int64_t Seek(void* opaque, std::int64_t offset, int whence) {
  auto& memory = *static_cast<Memory*>(opaque);
  const auto size = static_cast<std::int64_t>(memory.bytes.size());
  if (whence & AVSEEK_SIZE)
    return size;
  std::int64_t target = offset;
  switch (whence & ~AVSEEK_FORCE) {
    case SEEK_SET:
      break;
    case SEEK_CUR:
      target += static_cast<std::int64_t>(memory.position);
      break;
    case SEEK_END:
      target += size;
      break;
    default:
      return AVERROR(EINVAL);
  }
  if (target < 0 || target > size)
    return AVERROR(EINVAL);
  memory.position = static_cast<std::size_t>(target);
  return target;
}

struct Deleters {
  void operator()(AVFormatContext* context) const {
    avformat_close_input(&context);
  }
  void operator()(AVIOContext* io) const {
    if (io != nullptr)
      av_freep(&io->buffer);
    avio_context_free(&io);
  }
  void operator()(AVCodecContext* codec) const { avcodec_free_context(&codec); }
  void operator()(AVPacket* packet) const { av_packet_free(&packet); }
  void operator()(AVFrame* frame) const { av_frame_free(&frame); }
  void operator()(SwsContext* scale) const { sws_freeContext(scale); }
};
template<class T>
using Owned = std::unique_ptr<T, Deleters>;

/// One demuxer over the in-memory bytes, with only the best video stream
/// enabled.
struct Demuxer {
  Memory memory;
  Owned<AVIOContext> io;
  Owned<AVFormatContext> format;
  AVStream* stream{nullptr};

  Demuxer(const Demuxer&) = delete;
  Demuxer& operator=(const Demuxer&) = delete;
  // `io` points at `memory`.
  explicit Demuxer(std::span<const std::uint8_t> bytes) : memory{bytes} {
    // FFmpeg logs to stderr; keep warnings and errors only. The LGPL build
    // has no file protocol, so every open of custom I/O would log at info
    // level that the protocol is unknown.
    static const bool quiet = [] {
      av_log_set_level(AV_LOG_WARNING);
      return true;
    }();
    (void)quiet;
    auto* buffer = static_cast<std::uint8_t*>(av_malloc(kIoBuffer));
    if (buffer == nullptr)
      throw std::bad_alloc();
    io.reset(
        avio_alloc_context(buffer, kIoBuffer, 0, &memory, Read, nullptr, Seek));
    if (!io) {
      av_free(buffer);
      throw std::bad_alloc();
    }
    AVFormatContext* context = avformat_alloc_context();
    if (context == nullptr)
      throw std::bad_alloc();
    context->pb = io.get();
    context->flags |= AVFMT_FLAG_CUSTOM_IO;
    AVDictionary* options = nullptr;
    av_dict_set(&options, "format_whitelist", kFormats, 0);
    // Stream probing opens decoders too; only the allowed video decoders may
    // run on untrusted bytes. A build with audio decoders logs the refused
    // audio decoder once per stream; its stream is never read.
    av_dict_set(&options, "codec_whitelist", kDecoders, 0);
    const int opened =
        avformat_open_input(&context, nullptr, nullptr, &options);
    av_dict_free(&options);
    if (opened < 0)
      Fail("unsupported or malformed container; use MP4 or WebM", opened);
    format.reset(context);
    if (const int found = avformat_find_stream_info(context, nullptr);
        found < 0)
      Fail("cannot read stream information", found);
    const int index =
        av_find_best_stream(context, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (index < 0)
      Fail("no video stream", index);
    for (unsigned i = 0; i < context->nb_streams; ++i)
      context->streams[i]->discard =
          static_cast<int>(i) == index ? AVDISCARD_DEFAULT : AVDISCARD_ALL;
    stream = context->streams[index];
    if (stream->disposition & AV_DISPOSITION_ATTACHED_PIC)
      Fail("the only picture is cover art, not a video");
  }
};

/// Clockwise quarter turns that display the stored frames upright.
unsigned QuarterTurns(const AVStream& stream) {
  const auto* side = av_packet_side_data_get(
      stream.codecpar->coded_side_data, stream.codecpar->nb_coded_side_data,
      AV_PKT_DATA_DISPLAYMATRIX);
  if (side == nullptr || side->size < 9 * sizeof(std::int32_t))
    return 0;
  // av_display_rotation_get is counterclockwise in degrees.
  const double degrees = -av_display_rotation_get(
      reinterpret_cast<const std::int32_t*>(side->data));
  if (!(degrees == degrees))
    return 0;
  const long turns = std::lround(degrees / 90.0);
  return static_cast<unsigned>(((turns % 4) + 4) % 4);
}

Image Rotate(Image&& image, unsigned turns) {
  if (turns == 0)
    return std::move(image);
  const bool swap = turns % 2 == 1;
  Image rotated;
  rotated.width = swap ? image.height : image.width;
  rotated.height = swap ? image.width : image.height;
  rotated.pixels.resize(image.pixels.size());
  for (std::uint32_t y = 0; y < image.height; ++y)
    for (std::uint32_t x = 0; x < image.width; ++x) {
      std::uint32_t tx = x, ty = y;
      if (turns == 1) {
        tx = image.height - 1 - y;
        ty = x;
      } else if (turns == 2) {
        tx = image.width - 1 - x;
        ty = image.height - 1 - y;
      } else if (turns == 3) {
        tx = y;
        ty = image.width - 1 - x;
      }
      std::memcpy(
          rotated.pixels.data() + (std::size_t{ty} * rotated.width + tx) * 3,
          image.pixels.data() + (std::size_t{y} * image.width + x) * 3, 3);
    }
  return rotated;
}

void CheckLimits(const VideoDecodeLimits& limits) {
  if (std::chrono::steady_clock::now() > limits.deadline)
    Fail("decode time budget exceeded");
  if (limits.cancelled && limits.cancelled())
    Fail("request cancelled");
}

}  // namespace

void DecodeVideo(std::span<const std::uint8_t> bytes,
                 const VideoDecodeLimits& limits,
                 const VideoFrameSelector& select, const VideoFrameSink& sink) {
  if (bytes.empty())
    Fail("empty video");
  VideoStreamInfo info;
  std::uint32_t stored_width = 0, stored_height = 0;
  unsigned turns = 0;
  {
    // Count frames with the demuxer only: one packet per video frame.
    Demuxer demuxer(bytes);
    const auto* parameters = demuxer.stream->codecpar;
    if (parameters->width <= 0 || parameters->height <= 0)
      Fail("video stream has no frame size");
    stored_width = static_cast<std::uint32_t>(parameters->width);
    stored_height = static_cast<std::uint32_t>(parameters->height);
    turns = QuarterTurns(*demuxer.stream);
    info.width = turns % 2 == 1 ? stored_height : stored_width;
    info.height = turns % 2 == 1 ? stored_width : stored_height;
    if (std::uint64_t{info.width} * info.height > limits.max_frame_pixels)
      Fail("video frame exceeds the pixel limit");
    AVRational rate = demuxer.stream->avg_frame_rate;
    if (rate.num <= 0 || rate.den <= 0)
      rate = demuxer.stream->r_frame_rate;
    info.fps = rate.num > 0 && rate.den > 0 ? av_q2d(rate) : 0;
    Owned<AVPacket> packet(av_packet_alloc());
    if (!packet)
      throw std::bad_alloc();
    for (int read;
         (read = av_read_frame(demuxer.format.get(), packet.get())) >= 0;) {
      // Edit-list pre-roll packets are marked discard; their frames are
      // never output, so they are not frames of the video.
      if (packet->stream_index == demuxer.stream->index &&
          !(packet->flags & AV_PKT_FLAG_DISCARD))
        ++info.frames;
      av_packet_unref(packet.get());
      CheckLimits(limits);
    }
    if (info.frames == 0)
      Fail("video stream has no frames");
  }
  const auto indices = select(info);
  if (indices.empty())
    return;
  for (std::size_t i = 0; i < indices.size(); ++i)
    if (indices[i] >= info.frames || (i != 0 && indices[i] <= indices[i - 1]))
      throw std::logic_error("video frame selection is not increasing");

  Demuxer demuxer(bytes);
  const AVCodec* decoder =
      avcodec_find_decoder(demuxer.stream->codecpar->codec_id);
  if (decoder == nullptr)
    Fail("unsupported video codec");
  Owned<AVCodecContext> codec(avcodec_alloc_context3(decoder));
  if (!codec)
    throw std::bad_alloc();
  if (const int copied =
          avcodec_parameters_to_context(codec.get(), demuxer.stream->codecpar);
      copied < 0)
    Fail("invalid codec parameters", copied);
  codec->thread_count = 0;
  AVDictionary* codec_options = nullptr;
  av_dict_set(&codec_options, "codec_whitelist", kDecoders, 0);
  const int opened = avcodec_open2(codec.get(), decoder, &codec_options);
  av_dict_free(&codec_options);
  if (opened < 0)
    Fail("unsupported video codec", opened);

  Owned<AVPacket> packet(av_packet_alloc());
  Owned<AVFrame> frame(av_frame_alloc());
  if (!packet || !frame)
    throw std::bad_alloc();
  Owned<AVFrame> held(av_frame_alloc());
  if (!held)
    throw std::bad_alloc();
  Owned<SwsContext> scale;
  std::uint64_t decoded = 0;
  std::size_t next = 0;
  const auto convert = [&](const AVFrame& source) {
    if (source.width != static_cast<int>(stored_width) ||
        source.height != static_cast<int>(stored_height))
      Fail("video frame size changes within the stream");
    if (!scale) {
      scale.reset(
          sws_getContext(source.width, source.height,
                         static_cast<AVPixelFormat>(source.format),
                         source.width, source.height, AV_PIX_FMT_RGB24,
                         SWS_BICUBIC | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT,
                         nullptr, nullptr, nullptr));
      if (!scale)
        Fail("unsupported video pixel format");
      // The stream's own matrix and range; unspecified streams use BT.601.
      const int space = source.colorspace == AVCOL_SPC_UNSPECIFIED
                            ? SWS_CS_DEFAULT
                            : static_cast<int>(source.colorspace);
      sws_setColorspaceDetails(scale.get(), sws_getCoefficients(space),
                               source.color_range == AVCOL_RANGE_JPEG,
                               sws_getCoefficients(SWS_CS_DEFAULT), 1, 0,
                               1 << 16, 1 << 16);
    }
    Image image;
    image.width = stored_width;
    image.height = stored_height;
    image.pixels.resize(std::size_t{stored_width} * stored_height * 3);
    std::uint8_t* planes[4]{image.pixels.data(), nullptr, nullptr, nullptr};
    const int strides[4]{static_cast<int>(stored_width) * 3, 0, 0, 0};
    if (sws_scale(scale.get(), source.data, source.linesize, 0, source.height,
                  planes, strides) != source.height)
      Fail("cannot convert a video frame to RGB");
    return Rotate(std::move(image), turns);
  };
  // Returns true once every selected frame is delivered.
  const auto drain = [&]() -> bool {
    for (;;) {
      const int received = avcodec_receive_frame(codec.get(), frame.get());
      if (received == AVERROR(EAGAIN) || received == AVERROR_EOF)
        return false;
      if (received < 0)
        Fail("cannot decode a video frame", received);
      if (decoded++ == indices[next])
        sink(next++, convert(*frame));
      // Keep a reference to the latest frame for a short stream's tail.
      av_frame_unref(held.get());
      av_frame_move_ref(held.get(), frame.get());
      if (next == indices.size())
        return true;
    }
  };
  bool done = false;
  for (int read; !done && (read = av_read_frame(demuxer.format.get(),
                                                packet.get())) >= 0;) {
    CheckLimits(limits);
    if (packet->stream_index == demuxer.stream->index) {
      int sent;
      // A full decoder output queue takes the packet after a drain.
      while (!done && (sent = avcodec_send_packet(codec.get(), packet.get())) ==
                          AVERROR(EAGAIN))
        done = drain();
      av_packet_unref(packet.get());
      if (done)
        break;
      if (sent < 0)
        Fail("cannot decode the video stream", sent);
      done = drain();
    } else {
      av_packet_unref(packet.get());
    }
  }
  if (!done) {
    avcodec_send_packet(codec.get(), nullptr);
    done = drain();
  }
  if (!done) {
    // Fewer decodable frames than packets: the last decoded frame stands in.
    if (decoded == 0)
      Fail("video stream decodes no frames");
    const auto tail = convert(*held);
    while (next < indices.size()) {
      Image copy = tail;
      sink(next++, std::move(copy));
    }
  }
}

}  // namespace gufo::core
