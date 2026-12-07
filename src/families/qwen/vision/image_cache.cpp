#include "src/families/qwen/vision/image_cache.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

#include "src/families/qwen/vision/prompt.hpp"

namespace gufo::models::qwen::vision {

std::shared_ptr<const core::Image> ImageCache::Get(
    const std::shared_ptr<const std::vector<std::uint8_t>>& encoded,
    tokenization::ChatMessage::ImageDetail detail) {
  if (!encoded)
    throw std::invalid_argument("image input has no encoded bytes");
  const core::EncodedImageKey key(encoded, static_cast<unsigned>(detail));
  if (auto image = cache_.Find(key))
    return image;
  auto image = std::make_shared<const core::Image>(
      ResizeImage(core::DecodeImage(*encoded), detail));
  return cache_.Insert(key, image, image->pixels.capacity(),
                       encoded->capacity());
}

}  // namespace gufo::models::qwen::vision
