#include "src/models/mistral5/image.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/core/crypto/sha256.hpp"
#include "src/core/image.hpp"
#include "src/core/media/image_resize.hpp"

namespace gufo::models::mistral5 {
namespace {
using tokenization::ChatMessage;

template<class T>
void Hash(crypto::Sha256Hasher& hash, const T& value) {
  hash.Update({reinterpret_cast<const std::uint8_t*>(&value), sizeof(value)});
}

std::shared_ptr<const ImagePixels> Prepare(const Vision& config, ImageGrid grid,
                                           const core::Image& image) {
  const auto side = config.patch * config.merge;
  auto out = std::make_shared<ImagePixels>();
  out->grid = grid;
  out->rgb = core::ResizeRgbCubicF32(image.pixels, image.width, image.height,
                                     grid.cols * side, grid.rows * side);
  constexpr float mean[]{0.48145466F, 0.4578275F, 0.40821073F};
  constexpr float stddev[]{0.26862954F, 0.26130258F, 0.27577711F};
  for (std::size_t i = 0; i < out->rgb.size(); ++i)
    out->rgb[i] = (out->rgb[i] / 255.F - mean[i % 3]) / stddev[i % 3];

  // The model identity already includes the encoder weights. Include the
  // geometry, visual arithmetic revision and actual encoder input here.
  crypto::Sha256Hasher hash;
  Hash(hash, "pixtral-rgb-f32-v1");
  Hash(hash, grid.cols);
  Hash(hash, grid.rows);
  hash.Update({reinterpret_cast<const std::uint8_t*>(out->rgb.data()),
               out->rgb.size() * sizeof(float)});
  out->digest = hash.Finish();
  return out;
}
}  // namespace

ImageGrid GridFor(const Vision& config, unsigned width, unsigned height,
                  ChatMessage::ImageDetail detail) {
  if (!width || !height)
    throw std::invalid_argument("Mistral 5: empty image");
  const auto side = config.patch * config.merge;
  auto limit = config.max_image_size;
  if (detail == ChatMessage::ImageDetail::kLow)
    limit = std::min(limit, std::max(1U, 512U / side) * side);
  const auto longer = std::max(width, height);
  const auto tokens = [&](unsigned n) {
    if (longer > limit)
      n = std::max(1U, static_cast<unsigned>(
                           std::nearbyint(double(n) * limit / longer)));
    return (n - 1) / side + 1;
  };
  return {tokens(width), tokens(height)};
}

std::shared_ptr<const ImagePixels> ImageSpan::Pixels(
    const Vision& config) const {
  if (auto pixels = cached.lock())
    return pixels;
  return Prepare(config, grid, core::DecodeImage(*encoded));
}

void ImageRenderer::Append(const ChatMessage::ImagePart& part,
                           std::vector<std::uint32_t>& ids) const {
  const auto check = [&] {
    if (cancelled && cancelled())
      throw std::runtime_error("Mistral 5: image preparation cancelled");
  };
  check();
  if (part.video || !part.bytes || part.bytes->empty())
    throw std::invalid_argument("Mistral 5 needs a nonempty still image");
  core::EncodedImageKey key(part.bytes, static_cast<unsigned>(part.detail));
  auto pixels = cache ? cache->Find(key) : nullptr;
  core::Image image;
  if (!pixels)
    image = core::DecodeImage(*part.bytes);
  const auto grid =
      pixels ? pixels->grid
             : GridFor(config, image.width, image.height, part.detail);
  if (ids.size() > limit || grid.Tokens() > limit - ids.size())
    throw std::length_error("Mistral 5: image exceeds the context");
  check();
  if (prompt) {
    if (!pixels) {
      pixels = Prepare(config, grid, image);
      check();
      if (cache)
        pixels = cache->Insert(std::move(key), pixels,
                               pixels->rgb.capacity() * sizeof(float),
                               part.bytes->capacity());
    }
    const auto first = ids.size();
    prompt->cache_prefixes.push_back({first, prompt->cache_identity});
    crypto::Sha256Hasher hash;
    hash.Update(prompt->cache_identity);
    Hash(hash, std::uint64_t{first});
    hash.Update(pixels->digest);
    const auto digest = hash.Finish();
    prompt->cache_identity.assign(digest.begin(), digest.end());
    prompt->images.push_back({first, grid, pixels, part.bytes});
  }
  for (unsigned row = 0; row < grid.rows; ++row) {
    ids.insert(ids.end(), grid.cols, config.image_token);
    ids.push_back(row + 1 == grid.rows ? config.image_end_token
                                       : config.image_break_token);
  }
}
}  // namespace gufo::models::mistral5
