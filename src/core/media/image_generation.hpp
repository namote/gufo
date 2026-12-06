#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::media::image {
struct Image {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> rgba;
};

struct Request {
  std::string prompt;
  std::vector<Image> images;
  int width{1024};
  int height{1024};
  int steps{40};
  std::uint64_t seed{0};
};

struct Metrics {
  double prompt_ms{0};
  double denoise_ms{0};
  double vae_ms{0};
  double total_ms{0};
  std::size_t resident_weight_bytes{0};
};

struct Result {
  Image image;
  Metrics metrics;
};

using CancellationCheck = std::function<bool()>;
Image DecodeImage(std::span<const std::uint8_t>);
std::vector<std::uint8_t> EncodePng(const Image&);
void CheckImage(const Image&);

using Runner = std::function<Result(const Request&, const CancellationCheck&)>;
struct Factory {
  std::string_view model_id;
  bool (*accepts)(const std::filesystem::path&);
  Runner (*open)(const std::filesystem::path&);
  void (*validate)(const Request&);
};
std::span<const Factory> Entries();
}  // namespace gufo::media::image
