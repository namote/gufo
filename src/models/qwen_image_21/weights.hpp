#ifndef GUFO_MODELS_QWEN_IMAGE_21_WEIGHTS_HPP_
#define GUFO_MODELS_QWEN_IMAGE_21_WEIGHTS_HPP_

#include <array>
#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/json.hpp"

namespace gufo::models::qwen_image_21 {

struct Weight {
  std::vector<int> shape;
  const void* data{nullptr};
  std::size_t bytes{0};
  bool bf16{true};
};

json::Value ReadJson(const std::filesystem::path& path);

bool AcceptsPipeline(const std::filesystem::path& root);

class Weights {
public:
  explicit Weights(const std::filesystem::path& root);
  const Weight& Get(std::string_view name) const;
  bool Contains(std::string_view name) const;
  void Prefetch(std::string_view prefix) const;
  std::span<const float> LatentMean() const { return latent_mean_; }
  std::span<const float> LatentDeviation() const { return latent_deviation_; }

private:
  void Load(const std::filesystem::path& file, const std::string& prefix);
  std::vector<std::shared_ptr<void>> mappings_;
  std::vector<std::span<const std::byte>> regions_;
  std::map<std::string, Weight, std::less<>> weights_;
  std::array<float, 64> latent_mean_, latent_deviation_;
};

}  // namespace gufo::models::qwen_image_21
#endif
