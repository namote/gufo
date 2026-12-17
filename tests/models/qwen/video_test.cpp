// Video input for the shared Qwen vision family: frame sampling, resize and
// timestamps against values computed from the processor definition
// (Qwen3VLVideoProcessor with the checkpoints' video_preprocessor_config.json),
// container decoding (H.264/MP4, VP9/WebM, an audio track, display rotation),
// the license of the linked FFmpeg libraries (LGPL only, THIRD_PARTY_NOTICES),
// prompt framing, positions and cache identity. With an mmproj argument it
// also compares the GPU encoder's frame-pair forward with an F32 CPU forward
// written from the model definition.

#include "src/families/qwen/vision/video.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/image.hpp"
#include "src/core/media/image_resize.hpp"
#include "src/core/media/video_input.hpp"
#include "src/families/qwen/control_tokens.hpp"
#include "src/families/qwen/vision/image_cache.hpp"
#include "src/families/qwen/vision/prompt.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libswscale/swscale.h>
}

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/families/qwen/vision/encoder.hpp"
#endif

namespace {
using namespace gufo::models::qwen::vision;
namespace fs = std::filesystem;

void Require(bool condition, std::string_view message) {
  if (!condition)
    throw std::runtime_error("check failed: " + std::string(message));
}

template<class F>
bool Throws(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

fs::path Fixtures() {
  return GUFO_VIDEO_FIXTURES;
}

std::shared_ptr<const std::vector<std::uint8_t>> ReadFixture(
    std::string_view name) {
  return std::make_shared<const std::vector<std::uint8_t>>(
      gufo::core::ReadImageFile(Fixtures() / name));
}

// The FFmpeg libraries loaded at run time must be the LGPL-2.1-or-later
// build (.devops/nix/ffmpeg-lgpl.nix): a GPL, version3 or nonfree build would
// change the license of the linked binary.
void TestLicense() {
  constexpr std::string_view kLgpl = "LGPL version 2.1 or later";
  for (const char* license : {avformat_license(), avcodec_license(),
                              avutil_license(), swscale_license()})
    Require(license == kLgpl,
            "linked FFmpeg license is LGPL 2.1: " + std::string(license));
  const std::string configuration = avcodec_configuration();
  for (std::string_view flag :
       {"--enable-gpl", "--enable-version3", "--enable-nonfree"})
    Require(configuration.find(flag) == std::string::npos,
            "linked FFmpeg configured without " + std::string(flag));
}

// make_fixtures.py: frame i is one solid color.
std::array<int, 3> FixtureColor(unsigned i) {
  return {static_cast<int>((37 * i) % 256),
          static_cast<int>((91 * i + 40) % 256),
          static_cast<int>((173 * i + 200) % 256)};
}

void TestSampling() {
  using V = std::vector<std::uint64_t>;
  // Expected values computed with the definition's formulas.
  Require(SampleFrameIndices(20, 10, 0) == V{0, 6, 13, 19}, "20 @ 10 fps");
  Require(SampleFrameIndices(5, 30, 0) == V{0, 1, 3, 4}, "min frames");
  Require(SampleFrameIndices(7, 1, 0) == V{0, 1, 2, 3, 4, 5, 6}, "all");
  Require(SampleFrameIndices(61, 24, 0) == V{0, 15, 30, 45, 60}, "odd");
  const auto many = SampleFrameIndices(100000, 30, 0);
  Require(many.size() == 768 && many[1] == 130 && many[2] == 261 &&
              many.back() == 99999,
          "max frames");
  const auto ntsc = SampleFrameIndices(300, 29.97, 0);
  Require(
      ntsc.size() == 20 && ntsc[1] == 16 && ntsc[2] == 31 && ntsc[19] == 299,
      "29.97 fps");
  // A requested rate; an unknown source rate means 24.
  Require(SampleFrameIndices(20, 10, 5).size() == 10, "fps 5");
  Require(SampleFrameIndices(240, 0, 0).size() == 20, "unknown source fps");

  using P = std::pair<std::uint32_t, std::uint32_t>;
  Require(VideoFrameSize(4, 64, 48) == P{64, 64}, "small");
  Require(VideoFrameSize(4, 1920, 1080) == P{1920, 1088}, "1080p x4");
  Require(VideoFrameSize(60, 1920, 1080) == P{832, 480}, "1080p x60");
  Require(VideoFrameSize(768, 1920, 1080) == P{224, 128}, "1080p x768");
  Require(VideoFrameSize(10, 600, 20) == P{960, 32}, "thin");
  Require(VideoFrameSize(2, 1280, 720) == P{1280, 704}, "half to even");
  Require(VideoFrameSize(4, 10, 10) == P{32, 32}, "tiny");
  Require(VideoFrameSize(9, 3840, 2160) == P{2112, 1184}, "4K x9");
  Require(Throws([] { (void)VideoFrameSize(1, 64, 64); }), "one frame");
  Require(Throws([] { (void)VideoFrameSize(4, 6400, 31); }), "aspect");

  const V odd{0, 15, 30, 45, 60};
  const auto times = FrameGroupTimestamps(odd, 24);
  Require(times.size() == 3, "padded groups");
  Require(TimestampText(times[0]) == "<0.3 seconds>" &&
              TimestampText(times[1]) == "<1.6 seconds>" &&
              TimestampText(times[2]) == "<2.5 seconds>",
          "timestamps");
  Require(TimestampText(0.25) == "<0.2 seconds>", "half to even text");
}

void CheckSolid(std::string_view name, unsigned frames) {
  const auto bytes = ReadFixture(name);
  gufo::core::VideoStreamInfo seen;
  std::vector<gufo::core::Image> decoded;
  gufo::core::DecodeVideo(
      *bytes, {},
      [&](const gufo::core::VideoStreamInfo& info) {
        seen = info;
        std::vector<std::uint64_t> all(info.frames);
        for (std::uint64_t i = 0; i < info.frames; ++i)
          all[i] = i;
        decoded.resize(all.size());
        return all;
      },
      [&](std::size_t i, gufo::core::Image&& image) {
        decoded[i] = std::move(image);
      });
  Require(seen.width == 64 && seen.height == 48 && seen.frames == frames &&
              std::abs(seen.fps - 10) < 1e-9,
          std::string(name) + " stream info");
  for (unsigned i = 0; i < frames; ++i) {
    const auto& image = decoded[i];
    Require(image.width == 64 && image.height == 48, "frame size");
    const auto color = FixtureColor(i);
    // Centre pixel; 4:2:0 coding of a solid frame stays within a few levels.
    const auto* pixel = &image.pixels[(24 * 64 + 32) * 3];
    for (int c = 0; c < 3; ++c)
      Require(std::abs(int(pixel[c]) - color[c]) <= 8,
              std::string(name) + " frame " + std::to_string(i) + " color");
  }
}

void TestDecoding() {
  CheckSolid("solid_h264.mp4", 20);
  CheckSolid("solid_vp9.webm", 20);
  // The audio track is discarded, not decoded; frames are unchanged.
  CheckSolid("solid_audio.mp4", 20);

  // Stored 64x48 left red / right blue, displayed rotated 90 degrees
  // counterclockwise: 48x64 with blue on top and red below.
  const auto rotated = ReadFixture("split_rotated.mp4");
  gufo::core::Image frame;
  gufo::core::DecodeVideo(
      *rotated, {},
      [](const gufo::core::VideoStreamInfo& info) {
        Require(info.width == 48 && info.height == 64, "rotated size");
        return std::vector<std::uint64_t>{0};
      },
      [&](std::size_t, gufo::core::Image&& image) {
        frame = std::move(image);
      });
  Require(frame.width == 48 && frame.height == 64, "rotated frame");
  const auto at = [&](unsigned x, unsigned y, int c) {
    return int(frame.pixels[(y * 48 + x) * 3 + c]);
  };
  Require(at(24, 4, 2) > 200 && at(24, 4, 0) < 50, "top is blue");
  Require(at(24, 60, 0) > 200 && at(24, 60, 2) < 50, "bottom is red");

  // Decoding stops at the last selected frame.
  const auto bytes = ReadFixture("solid_h264.mp4");
  unsigned delivered = 0;
  gufo::core::DecodeVideo(
      *bytes, {},
      [](const gufo::core::VideoStreamInfo&) {
        return std::vector<std::uint64_t>{2, 5};
      },
      [&](std::size_t i, gufo::core::Image&& image) {
        const auto color = FixtureColor(i == 0 ? 2 : 5);
        Require(std::abs(int(image.pixels[(24 * 64 + 32) * 3]) - color[0]) <= 8,
                "selected frame");
        ++delivered;
      });
  Require(delivered == 2, "selected count");

  // Malformed input, an image and an expired budget are rejected.
  const std::vector<std::uint8_t> junk(4096, 7);
  const auto select_all = [](const gufo::core::VideoStreamInfo&) {
    return std::vector<std::uint64_t>{0};
  };
  const auto ignore = [](std::size_t, gufo::core::Image&&) {};
  Require(
      Throws([&] { gufo::core::DecodeVideo(junk, {}, select_all, ignore); }),
      "junk");
  gufo::core::VideoDecodeLimits expired;
  expired.deadline = std::chrono::steady_clock::now();
  Require(Throws([&] {
            gufo::core::DecodeVideo(*bytes, expired, select_all, ignore);
          }),
          "deadline");
  gufo::core::VideoDecodeLimits cancelled;
  cancelled.cancelled = [] { return true; };
  Require(Throws([&] {
            gufo::core::DecodeVideo(*bytes, cancelled, select_all, ignore);
          }),
          "cancelled");
  gufo::core::VideoDecodeLimits small;
  small.max_frame_pixels = 64 * 47;
  Require(Throws([&] {
            gufo::core::DecodeVideo(*bytes, small, select_all, ignore);
          }),
          "pixel limit");

  // Sampling and resize as the processor defines them.
  const auto video = PrepareVideo(*bytes, 0);
  Require(video.frames.size() == 4 && video.timestamps.size() == 2,
          "prepared video");
  for (unsigned i = 0; i < 4; ++i) {
    const auto& image = *video.frames[i];
    Require(image.width == 64 && image.height == 64, "resized frame");
    const auto color = FixtureColor(std::array{0U, 6U, 13U, 19U}[i]);
    Require(std::abs(int(image.pixels[(32 * 64 + 32) * 3 + 1]) - color[1]) <= 8,
            "sampled frame order");
  }
}

void TestTransport() {
  gufo::core::ImageReadBudget budget;
  Require(Throws([&] {
            (void)gufo::core::ReadVideoUrl("data:video/mp4;base64,AQID",
                                           budget);
          }),
          "videos off by default");
  budget.accepts_videos = true;
  Require(
      gufo::core::ReadVideoUrl("data:video/mp4;base64,AQID", budget).size() ==
          3,
      "mp4 data URL");
  Require(budget.remaining_bytes == gufo::core::kMaxEncodedImageBytes,
          "video bytes do not spend the image budget");
  Require(
      gufo::core::ReadVideoUrl("data:video/webm;base64,AQID", budget).size() ==
          3,
      "webm data URL");
  Require(Throws([&] {
            (void)gufo::core::ReadVideoUrl("data:image/png;base64,AQID",
                                           budget);
          }),
          "image type as video");
  budget.remaining_video_bytes = 2;
  Require(Throws([&] {
            (void)gufo::core::ReadVideoUrl("data:video/mp4;base64,AQID",
                                           budget);
          }),
          "video byte budget");
  Require(Throws([&] {
            (void)gufo::core::ReadVideoUrl("https://127.0.0.1:1/v.mp4", budget);
          }),
          "private address");
}

std::unique_ptr<gufo::tokenization::QwenTokenizer> ToyTokenizer() {
  using namespace gufo::tokenization;
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i)
    vocab.emplace_back(1, static_cast<char>(i));
  std::unordered_map<std::string, TokenId> specials;
  for (std::string_view token : std::initializer_list<std::string_view>{
           kImStart, kImEnd, kThinkStart, kThinkEnd, kVisionStart, kVisionEnd,
           kImagePad, kVideoPad}) {
    specials[std::string(token)] = static_cast<TokenId>(vocab.size());
    vocab.emplace_back(token);
  }
  auto tokenizer = QwenTokenizer::CreateFromVocabulary(vocab, {}, specials);
  Require(tokenizer != nullptr, "toy tokenizer");
  return tokenizer;
}

void TestPrompt() {
  using namespace gufo::tokenization;
  const auto tokenizer = ToyTokenizer();
  const auto video_pad = *tokenizer->FindSpecialToken(kVideoPad);
  const auto request =
      [&](std::shared_ptr<const std::vector<std::uint8_t>> bytes) {
        std::vector<ChatMessage> messages{{ChatRole::kUser, "What changes?"}};
        ChatMessage::ImagePart part{0, std::move(bytes)};
        part.video = true;
        messages[0].images.push_back(part);
        return messages;
      };
  ImageCache cache;
  const auto h264 = ReadFixture("solid_h264.mp4");
  const auto messages = request(h264);
  const auto prompt =
      Prepare(*tokenizer, messages, {}, {}, "fixture", 4096, &cache);
  // Two frame pairs of 64x64 frames: 2x2 merged tokens each.
  Require(prompt.images.size() == 2 && prompt.rope.images.size() == 2,
          "frame groups");
  for (const auto& image : prompt.images) {
    Require(image.next != nullptr && image.grid.height == 2 &&
                image.grid.width == 2,
            "frame pair grid");
    for (unsigned i = 0; i < 4; ++i)
      Require(prompt.tokens[image.grid.offset + i] == video_pad, "pads");
  }
  const auto text = tokenizer->Decode(prompt.tokens);
  const std::string pads = [] {
    std::string run;
    for (int i = 0; i < 4; ++i)
      run += kVideoPad;
    return run;
  }();
  const std::string framing =
      std::string(kVisionStart) + "<0.3 seconds>" + std::string(kVisionStart) +
      pads + std::string(kVisionEnd) + "<1.6 seconds>" +
      std::string(kVisionStart) + pads + std::string(kVisionEnd) +
      std::string(kVisionEnd) + "What changes?";
  Require(text.find(framing) != std::string::npos, "video framing: " + text);
  // Text after a frame pair continues at its start + max(h, w).
  const auto& first = prompt.rope.images[0];
  const auto start = prompt.rope.Position(first.offset)[0];
  Require(prompt.rope.Position(first.offset + 4)[0] == start + 2,
          "position after a frame pair");
  Require(prompt.rope.Position(first.offset + 3) ==
              std::array<std::int32_t, 3>{start, start + 1, start + 1},
          "frame pair positions");

  // Cache identity: the same video and text agree; another video with the
  // same text never shares a continuation.
  const auto again = Prepare(*tokenizer, request(ReadFixture("solid_h264.mp4")),
                             {}, {}, "fixture", 4096, &cache);
  Require(again.cache_identity == prompt.cache_identity, "same video");
  Require(cache.GetVideoStats().hits == 1, "video cache hit");
  const auto other = Prepare(*tokenizer, request(ReadFixture("solid_vp9.webm")),
                             {}, {}, "fixture", 4096, &cache);
  Require(other.tokens == prompt.tokens, "same framing tokens");
  Require(other.cache_identity != prompt.cache_identity, "other video");
  Require(!std::ranges::equal(other.IdentityForPrefix(prompt.tokens.size()),
                              prompt.IdentityForPrefix(prompt.tokens.size())),
          "other video prefix identity");
  // Same frames, other sampling rate: different groups.
  auto faster = request(h264);
  faster[0].images[0].fps = 5;
  const auto dense =
      Prepare(*tokenizer, faster, {}, {}, "fixture", 4096, &cache);
  Require(dense.images.size() == 5, "fps 5 groups");
  // A video consumes context like any visual input.
  bool exceeded = false;
  try {
    (void)Prepare(*tokenizer, messages, {}, {}, "fixture", 40, &cache);
  } catch (const std::length_error&) {
    exceeded = true;
  }
  Require(exceeded, "video exceeds context");
}

#if defined(ENGINE_ENABLE_HIP)
// F32 CPU forward of the Qwen3-VL vision tower and merger for one frame pair,
// from the model definition: Conv3d patch embedding over (channel, time, 16,
// 16), bilinear (align-corners) 48x48 position table, 27 pre-norm blocks with
// 2D rotary attention over the frame pair, then the 2x2 patch merger.
class Reference {
public:
  explicit Reference(const fs::path& path)
      : gguf_(gufo::core::GgufReader::OpenFile(path)) {
    Require(gguf_ != nullptr, "open mmproj");
  }

  std::vector<float> Tensor(const std::string& name) const {
    const auto* info = gguf_->FindTensor(name);
    Require(info != nullptr, "tensor " + name);
    std::vector<float> values(info->ElementCount());
    if (info->type == gufo::core::GgmlType::kF32) {
      std::copy_n(static_cast<const float*>(info->data), values.size(),
                  values.begin());
    } else {
      Require(info->type == gufo::core::GgmlType::kBF16, "bf16 " + name);
      const auto* raw = static_cast<const std::uint16_t*>(info->data);
      for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint32_t bits = std::uint32_t{raw[i]} << 16;
        std::memcpy(&values[i], &bits, 4);
      }
    }
    return values;
  }

  // y[r][o] = sum_i W[o][i] x[r][i] + b[o]; GGUF {in, out} is row-major out.
  static std::vector<float> Linear(const std::vector<float>& x,
                                   std::size_t rows, std::size_t in,
                                   const std::vector<float>& w,
                                   const std::vector<float>& b) {
    const std::size_t out = b.size();
    std::vector<float> y(rows * out);
#pragma omp parallel for collapse(2)
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t o = 0; o < out; ++o) {
        double sum = b[o];
        for (std::size_t i = 0; i < in; ++i)
          sum += double(w[o * in + i]) * x[r * in + i];
        y[r * out + o] = float(sum);
      }
    return y;
  }

  static std::vector<float> Norm(const std::vector<float>& x, std::size_t rows,
                                 std::size_t width, const std::vector<float>& g,
                                 const std::vector<float>& b) {
    std::vector<float> y(x.size());
    for (std::size_t r = 0; r < rows; ++r) {
      double mean = 0, var = 0;
      for (std::size_t i = 0; i < width; ++i)
        mean += x[r * width + i];
      mean /= width;
      for (std::size_t i = 0; i < width; ++i)
        var += (x[r * width + i] - mean) * (x[r * width + i] - mean);
      var /= width;
      const double scale = 1 / std::sqrt(var + 1e-6);
      for (std::size_t i = 0; i < width; ++i)
        y[r * width + i] =
            float((x[r * width + i] - mean) * scale * g[i] + b[i]);
    }
    return y;
  }

  std::vector<float> Forward(const gufo::core::Image& a,
                             const gufo::core::Image& b) const {
    constexpr std::size_t D = 1152, H = 16, Hd = 72, P = 16;
    const unsigned gw = a.width / P, gh = a.height / P;
    const std::size_t n = std::size_t{gw} * gh;
    // Merge order: 2x2 blocks row-major, patches row-major inside a block.
    std::vector<std::pair<unsigned, unsigned>> cell(n);  // (y, x)
    for (std::size_t t = 0; t < n; ++t) {
      const auto group = t / 4, inner = t % 4;
      cell[t] = {unsigned(group / (gw / 2) * 2 + inner / 2),
                 unsigned(group % (gw / 2) * 2 + inner % 2)};
    }
    const auto w0 = Tensor("v.patch_embd.weight");
    const auto w1 = Tensor("v.patch_embd.weight.1");
    const auto bias = Tensor("v.patch_embd.bias");
    const auto table = Tensor("v.position_embd.weight");
    std::vector<float> x(n * D);
    for (std::size_t t = 0; t < n; ++t) {
      const auto [py, px] = cell[t];
      // Bilinear position, align corners over the 48x48 table.
      const auto coord = [](unsigned p, unsigned dim) {
        return dim > 1 ? double(p) * 47 / (dim - 1) : 0.0;
      };
      const double fy = coord(py, gh), fx = coord(px, gw);
      const unsigned y0 = unsigned(fy), x0 = unsigned(fx),
                     y1 = std::min(y0 + 1, 47U), x1 = std::min(x0 + 1, 47U);
      const double dy = fy - y0, dx = fx - x0;
      for (std::size_t o = 0; o < D; ++o) {
        double sum = bias[o];
        for (unsigned c = 0; c < 3; ++c)
          for (unsigned ky = 0; ky < P; ++ky)
            for (unsigned kx = 0; kx < P; ++kx) {
              const auto at =
                  ((std::size_t(py) * P + ky) * a.width + px * P + kx) * 3 + c;
              const auto norm = [](std::uint8_t v) {
                return (v / 255.0 - 0.5) / 0.5;
              };
              const auto k = ((o * 3 + c) * P + ky) * P + kx;
              sum += w0[k] * norm(a.pixels[at]) + w1[k] * norm(b.pixels[at]);
            }
        const auto row = [&](unsigned yy, unsigned xx) {
          return double(table[(std::size_t(yy) * 48 + xx) * D + o]);
        };
        sum += row(y0, x0) * (1 - dy) * (1 - dx) + row(y0, x1) * (1 - dy) * dx +
               row(y1, x0) * dy * (1 - dx) + row(y1, x1) * dy * dx;
        x[t * D + o] = float(sum);
      }
    }
    for (unsigned layer = 0; layer < 27; ++layer) {
      const auto p = "v.blk." + std::to_string(layer) + ".";
      auto h = Norm(x, n, D, Tensor(p + "ln1.weight"), Tensor(p + "ln1.bias"));
      auto qkv = Linear(h, n, D, Tensor(p + "attn_qkv.weight"),
                        Tensor(p + "attn_qkv.bias"));
      // 2D rotary: the first 18 frequency pairs rotate by the row, the next
      // 18 by the column; rotate_half pairs d with d + 36.
      for (std::size_t t = 0; t < n; ++t)
        for (unsigned part = 0; part < 2; ++part)
          for (unsigned head = 0; head < H; ++head) {
            float* v = &qkv[t * 3 * D + part * D + head * Hd];
            std::array<float, Hd> out{};
            for (unsigned d = 0; d < Hd; ++d) {
              const unsigned j = d % 36, i = j % 18;
              const double pos = j < 18 ? cell[t].first : cell[t].second;
              const double angle = pos * std::pow(10000.0, -2.0 * i / 36);
              const double rotated = d < 36 ? -v[d + 36] : v[d - 36];
              out[d] =
                  float(v[d] * std::cos(angle) + rotated * std::sin(angle));
            }
            std::copy(out.begin(), out.end(), v);
          }
      std::vector<float> attended(n * D);
#pragma omp parallel for collapse(2)
      for (std::size_t head = 0; head < H; ++head)
        for (std::size_t q = 0; q < n; ++q) {
          std::vector<double> score(n);
          double peak = -1e300;
          for (std::size_t k = 0; k < n; ++k) {
            double dot = 0;
            for (unsigned d = 0; d < Hd; ++d)
              dot += double(qkv[q * 3 * D + head * Hd + d]) *
                     qkv[k * 3 * D + D + head * Hd + d];
            score[k] = dot / std::sqrt(double(Hd));
            peak = std::max(peak, score[k]);
          }
          double total = 0;
          for (auto& s : score)
            total += s = std::exp(s - peak);
          for (unsigned d = 0; d < Hd; ++d) {
            double sum = 0;
            for (std::size_t k = 0; k < n; ++k)
              sum += score[k] * qkv[k * 3 * D + 2 * D + head * Hd + d];
            attended[q * D + head * Hd + d] = float(sum / total);
          }
        }
      const auto o = Linear(attended, n, D, Tensor(p + "attn_out.weight"),
                            Tensor(p + "attn_out.bias"));
      for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += o[i];
      h = Norm(x, n, D, Tensor(p + "ln2.weight"), Tensor(p + "ln2.bias"));
      auto up = Linear(h, n, D, Tensor(p + "ffn_up.weight"),
                       Tensor(p + "ffn_up.bias"));
      for (auto& v : up) {
        const double z = v;
        v = float(
            0.5 * z *
            (1 + std::tanh(std::sqrt(2 / M_PI) * (z + 0.044715 * z * z * z))));
      }
      const auto down =
          Linear(up, n, up.size() / n, Tensor(p + "ffn_down.weight"),
                 Tensor(p + "ffn_down.bias"));
      for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += down[i];
    }
    const auto normed =
        Norm(x, n, D, Tensor("v.post_ln.weight"), Tensor("v.post_ln.bias"));
    auto merged = Linear(normed, n / 4, 4 * D, Tensor("mm.0.weight"),
                         Tensor("mm.0.bias"));
    for (auto& v : merged)
      v = float(0.5 * v * (1 + std::erf(v / std::sqrt(2.0))));
    return Linear(merged, n / 4, 4 * D, Tensor("mm.2.weight"),
                  Tensor("mm.2.bias"));
  }

private:
  std::unique_ptr<gufo::core::GgufReader> gguf_;
};

gufo::core::Image Gradient(unsigned width, unsigned height, unsigned seed) {
  gufo::core::Image image{width, height,
                          std::vector<std::uint8_t>(width * height * 3)};
  for (unsigned y = 0; y < height; ++y)
    for (unsigned x = 0; x < width; ++x)
      for (unsigned c = 0; c < 3; ++c)
        image.pixels[(y * width + x) * 3 + c] = static_cast<std::uint8_t>(
            (x * (3 + c + seed) + y * (5 + 2 * c) + 40 * seed * (c + 1)) % 256);
  return image;
}

double MinCosine(std::span<const float> a, std::span<const float> b,
                 std::size_t width) {
  double worst = 1;
  for (std::size_t r = 0; r < a.size() / width; ++r) {
    double ab = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < width; ++i) {
      ab += double(a[r * width + i]) * b[r * width + i];
      aa += double(a[r * width + i]) * a[r * width + i];
      bb += double(b[r * width + i]) * b[r * width + i];
    }
    worst = std::min(worst, ab / std::sqrt(aa * bb));
  }
  return worst;
}

std::vector<float> Download(const Encoder::Embedding& embedding) {
  std::vector<float> host(std::size_t{embedding.rows()} * embedding.width());
  if (hipMemcpy(host.data(), embedding.data(), host.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    throw std::runtime_error("cannot copy embedding");
  return host;
}

int CompareEncoder(const fs::path& mmproj, std::uint32_t width) {
  const auto a = Gradient(96, 64, 1), b = Gradient(96, 64, 2);
  Encoder encoder(mmproj, width);
  const auto pair = Download(*encoder.Encode(a, {}, {}, &b));
  const auto swapped = Download(*encoder.Encode(b, {}, {}, &a));
  const auto still = Download(*encoder.Encode(a));
  const Reference cpu(mmproj);
  const auto reference = cpu.Forward(a, b);
  const auto reference_swapped = cpu.Forward(b, a);
  const auto reference_still = cpu.Forward(a, a);
  const double pair_cos = MinCosine(pair, reference, width);
  const double swapped_cos = MinCosine(swapped, reference_swapped, width);
  const double still_cos = MinCosine(still, reference_still, width);
  // Temporal order matters: (a, b) against the (b, a) reference must be
  // farther than against its own, so swapped temporal kernels would fail.
  const double order_cos = MinCosine(pair, reference_swapped, width);
  const double reference_order = MinCosine(reference, reference_swapped, width);
  std::cout << "frame pair 96x64: min row cosine vs F32 " << pair_cos
            << "; swapped pair " << swapped_cos << "; still image " << still_cos
            << "; pair vs swapped reference " << order_cos
            << " (F32 pair vs swapped " << reference_order << ")\n";
  Require(pair_cos > 0.99 && swapped_cos > 0.99 && still_cos > 0.99,
          "encoder vs F32 reference");
  Require(order_cos < pair_cos && reference_order < 0.999,
          "temporal frame order reaches the encoder");
  return 0;
}

int TimeEncoder(const fs::path& mmproj, std::uint32_t width,
                std::uint32_t frame_width, std::uint32_t frame_height,
                unsigned repeats) {
  const auto a = Gradient(frame_width, frame_height, 1);
  const auto b = Gradient(frame_width, frame_height, 2);
  Encoder encoder(mmproj, width);
  encoder.Upload();
  (void)encoder.Encode(a, {}, {}, &b);
  for (unsigned run = 0; run < repeats; ++run) {
    const auto start = std::chrono::steady_clock::now();
    const auto result = encoder.Encode(a, {}, {}, &b);
    std::cout << "encode pair " << frame_width << 'x' << frame_height
              << " run=" << run << " ms="
              << std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - start)
                     .count()
              << " tokens=" << result->rows() << '\n';
  }
  return 0;
}
#endif

int TimeDecode(const fs::path& video, double fps, unsigned repeats) {
  std::ifstream input(video, std::ios::binary);
  const std::vector<std::uint8_t> bytes(std::istreambuf_iterator<char>(input),
                                        {});
  Require(!bytes.empty(), "read video");
  for (unsigned run = 0; run < repeats; ++run) {
    const auto start = std::chrono::steady_clock::now();
    const auto prepared = PrepareVideo(bytes, fps);
    std::cout << "prepare " << video.filename().string() << " run=" << run
              << " ms="
              << std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - start)
                     .count()
              << " frames=" << prepared.frames.size()
              << " size=" << prepared.frames[0]->width << 'x'
              << prepared.frames[0]->height << '\n';
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    if (args.empty()) {
      TestLicense();
      TestSampling();
      TestDecoding();
      TestTransport();
      TestPrompt();
      std::cout << "FFmpeg " << av_version_info() << ", " << avcodec_license()
                << "\nvideo license, sampling, decoding, transport and prompt: "
                   "passed\n";
      return 0;
    }
    if (args.size() == 4 && args[0] == "--decode-time")
      return TimeDecode(argv[2], std::stod(argv[3]), std::stoul(argv[4]));
#if defined(ENGINE_ENABLE_HIP)
    if (args.size() == 3 && args[0] == "--encoder")
      return CompareEncoder(argv[2], std::stoul(argv[3]));
    if (args.size() == 6 && args[0] == "--time")
      return TimeEncoder(argv[2], std::stoul(argv[3]), std::stoul(argv[4]),
                         std::stoul(argv[5]), std::stoul(argv[6]));
#endif
    std::cerr << "usage: qwen_video_test\n"
                 "       qwen_video_test --decode-time VIDEO FPS REPEATS\n"
                 "       qwen_video_test --encoder MMPROJ OUTPUT_WIDTH\n"
                 "       qwen_video_test --time MMPROJ OUTPUT_WIDTH W H "
                 "REPEATS\n";
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
