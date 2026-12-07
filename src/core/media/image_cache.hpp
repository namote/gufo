#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::core {

struct EncodedImageKey {
  std::shared_ptr<const std::vector<std::uint8_t>> bytes;
  unsigned detail;
  std::size_t hash;

  EncodedImageKey(std::shared_ptr<const std::vector<std::uint8_t>> encoded,
                  unsigned image_detail)
      : bytes(std::move(encoded)),
        detail(image_detail),
        hash(std::hash<std::string_view>{}(std::string_view(
            reinterpret_cast<const char*>(bytes->data()), bytes->size()))) {}

  bool operator==(const EncodedImageKey& other) const {
    return detail == other.detail && hash == other.hash &&
           (bytes == other.bytes || *bytes == *other.bytes);
  }
};

struct ImageCacheStats {
  std::size_t entries{}, pixel_bytes{}, encoded_bytes{}, hits{}, misses{},
      evictions{};
};

// Values can own GPU memory. Drop evicted references outside the mutex and
// let active prompts retain their own reference.
template<class Key, class Value>
class ImageResultCache {
public:
  using Pointer = std::shared_ptr<const Value>;
  explicit ImageResultCache(std::size_t capacity) : capacity_(capacity) {}

  Pointer Find(const Key& key) {
    std::lock_guard lock(mutex_);
    auto hit = Touch(key);
    if (hit)
      ++stats_.hits;
    else
      ++stats_.misses;
    return hit;
  }

  Pointer Insert(Key key, Pointer value, std::size_t pixels,
                 std::size_t encoded = 0) {
    if (pixels > capacity_ || encoded > capacity_ - pixels)
      return value;
    std::list<Entry> evicted;
    std::lock_guard lock(mutex_);
    if (auto hit = Touch(key))
      return hit;
    entries_.push_front({std::move(key), value, pixels, encoded});
    while (stats_.pixel_bytes + stats_.encoded_bytes >
           capacity_ - pixels - encoded) {
      stats_.pixel_bytes -= entries_.back().pixels;
      stats_.encoded_bytes -= entries_.back().encoded;
      evicted.splice(evicted.begin(), entries_, std::prev(entries_.end()));
      ++stats_.evictions;
    }
    stats_.pixel_bytes += pixels;
    stats_.encoded_bytes += encoded;
    return value;
  }

  ImageCacheStats Stats() const {
    std::lock_guard lock(mutex_);
    auto stats = stats_;
    stats.entries = entries_.size();
    return stats;
  }

private:
  struct Entry {
    Key key;
    Pointer value;
    std::size_t pixels, encoded;
  };
  Pointer Touch(const Key& key) {
    auto it = std::find_if(entries_.begin(), entries_.end(),
                           [&](const Entry& e) { return e.key == key; });
    if (it == entries_.end())
      return {};
    entries_.splice(entries_.begin(), entries_, it);
    return it->value;
  }
  const std::size_t capacity_;
  mutable std::mutex mutex_;
  std::list<Entry> entries_;
  ImageCacheStats stats_;
};

}  // namespace gufo::core
