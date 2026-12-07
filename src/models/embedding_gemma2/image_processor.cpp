#include "src/models/embedding_gemma2/image_processor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "src/core/json.hpp"
#include "src/core/media/image_resize.hpp"

namespace gufo::models::embedding_gemma2 {
namespace {}  // namespace

bool ValidateImageProcessor(const std::string& model_dir, std::string* error) {
  std::ifstream file(std::filesystem::path(model_dir) /
                     "processor_config.json");
  std::ostringstream contents;
  contents << file.rdbuf();
  try {
    const auto root = json::parse(contents.str());
    const auto* config = root.find("image_processor");
    const auto enabled = [&](const char* key, bool expected) {
      const auto* value = config ? config->find(key) : nullptr;
      return value && value->is_bool() && value->as_bool() == expected;
    };
    if (config && config->is_object() &&
        config->member_str("image_processor_type") == "Gemma4ImageProcessor" &&
        enabled("do_convert_rgb", true) && enabled("do_resize", true) &&
        enabled("do_rescale", true) && enabled("do_normalize", false) &&
        config->member_size("patch_size") == 16 &&
        config->member_size("pooling_kernel_size") == 3 &&
        config->member_size("max_soft_tokens") == 280 &&
        config->member_size("resample") == 3 &&
        std::abs(config->member_double("rescale_factor") - 1.0 / 255.0) <
            1e-15) {
      return true;
    }
  } catch (const std::exception&) {
  }
  if (error)
    *error =
        "embedding_gemma2: unsupported or missing image processor "
        "configuration";
  return false;
}

ImagePatches ProcessImage(const core::Image& image) {
  if (image.width == 0 || image.height == 0 || image.width > kMaxImageSide ||
      image.height > kMaxImageSide ||
      std::size_t{image.width} * image.height > core::kMaxImagePixels ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3) {
    throw std::invalid_argument(
        "invalid embedding image dimensions or RGB data");
  }
  constexpr int kBudget = 280;
  constexpr int kStride = 48;
  const double factor =
      std::sqrt((kBudget * 9.0 * 256) /
                (static_cast<double>(image.width) * image.height));
  int height =
      static_cast<int>(std::floor(factor * image.height / kStride)) * kStride;
  int width =
      static_cast<int>(std::floor(factor * image.width / kStride)) * kStride;
  if (height == 0) {
    height = kStride;
    width = static_cast<int>(
                std::min<std::uint32_t>(image.width / image.height, kBudget)) *
            kStride;
  } else if (width == 0) {
    width = kStride;
    height = static_cast<int>(
                 std::min<std::uint32_t>(image.height / image.width, kBudget)) *
             kStride;
  }
  const auto resized =
      core::ResizeRgb(image.pixels, image.width, image.height, width, height,
                      core::ImageFilter::Bicubic);
  ImagePatches result;
  result.rows = static_cast<std::uint32_t>(height / 16);
  result.columns = static_cast<std::uint32_t>(width / 16);
  result.pixels.reserve(resized.size());
  for (int py = 0; py < height; py += 16) {
    for (int px = 0; px < width; px += 16) {
      for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
          for (int c = 0; c < 3; ++c) {
            result.pixels.push_back(
                resized[((py + y) * width + px + x) * 3 + c] * (1.0F / 255.0F));
          }
        }
      }
    }
  }
  return result;
}

}  // namespace gufo::models::embedding_gemma2
