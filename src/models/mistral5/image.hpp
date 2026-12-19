#pragma once

#include <array>
#include <functional>
#include <memory>

#include "src/core/chat/message.hpp"
#include "src/core/media/image_cache.hpp"
#include "src/core/text/text_model_runner.hpp"
#include "src/models/mistral5/config.hpp"

namespace gufo::models::mistral5 {

// Width and height in merged tokens. Each row has a trailing control
// token which keeps its ordinary learned text embedding.
struct ImageGrid {
  unsigned cols{}, rows{};
  std::size_t Features() const { return std::size_t{cols} * rows; }
  std::size_t Tokens() const { return Features() + rows; }
  bool operator==(const ImageGrid&) const = default;
};
ImageGrid GridFor(const Vision&, unsigned width, unsigned height,
                  tokenization::ChatMessage::ImageDetail);

struct ImagePixels {
  ImageGrid grid;
  std::vector<float> rgb;  // normalized interleaved RGB, before patchification
  std::array<std::uint8_t, 32> digest;
};
using ImageCache = core::ImageResultCache<core::EncodedImageKey, ImagePixels>;

struct ImageSpan {
  std::size_t first;
  ImageGrid grid;
  // Only the bounded CPU cache pins expanded pixels. A queued or cached
  // prompt retains the original compressed bytes to recreate an evicted image.
  std::weak_ptr<const ImagePixels> cached;
  std::shared_ptr<const std::vector<std::uint8_t>> encoded;
  std::shared_ptr<const ImagePixels> Pixels(const Vision& config) const;
};

struct ImagePrompt final : server::TextPromptContext {
  std::vector<ImageSpan> images;
};

// During token counting only the dimensions are needed. During preparation
// also retain the pixels and bind each prefix to the images it contains.
struct ImageRenderer {
  const Vision& config;
  std::size_t limit;
  ImagePrompt* prompt{};
  ImageCache* cache{};
  std::function<bool()> cancelled{};

  void Append(const tokenization::ChatMessage::ImagePart&,
              std::vector<std::uint32_t>& ids) const;
};
}  // namespace gufo::models::mistral5
