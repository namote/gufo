#include "vision_image.hpp"

#include <algorithm>
#include <cmath>

#include "src/core/media/image_resize.hpp"
#include "src/families/vision/image_grid.hpp"

namespace gufo::models::inkling2::vision {

static int AlignUp(int v) {
  return (v + kAlign - 1) / kAlign * kAlign;
}

ImagePlan PlanImage(int w, int h) {
  ImagePlan p;
  p.src_w = w;
  p.src_h = h;
  if (int64_t(AlignUp(w)) * AlignUp(h) > kMaxPixels) {
    auto round_f = [](float x) { return int(std::round(x / kAlign)) * kAlign; };
    int wb = std::max(kAlign, round_f(float(w)));
    int hb = std::max(kAlign, round_f(float(h)));
    if (int64_t(hb) * wb > kMaxPixels) {
      const auto [width, height] =
          families::vision::FitPatchBudget<float>(w, h, kAlign, kMaxPixels);
      wb = width;
      hb = height;
    }
    p.src_w = wb;
    p.src_h = hb;
    p.downscaled = true;
  }
  p.pad_w = AlignUp(p.src_w);
  p.pad_h = AlignUp(p.src_h);
  p.grid_w = p.pad_w / kPatch;
  p.grid_h = p.pad_h / kPatch;
  p.tok_w = p.pad_w / kAlign;
  p.tok_h = p.pad_h / kAlign;
  p.n_tokens = p.tok_w * p.tok_h;
  return p;
}

bool ShrinkToFit(core::Image* img, unsigned max_side) {
  const auto longest = std::max(img->width, img->height);
  if (max_side < 1 || longest <= max_side)
    return false;
  const float k = float(max_side) / float(longest);
  const auto dw =
      static_cast<unsigned>(std::max(1L, std::lround(img->width * k)));
  const auto dh =
      static_cast<unsigned>(std::max(1L, std::lround(img->height * k)));
  *img = {dw, dh,
          core::ResizeRgb(img->pixels, img->width, img->height, dw, dh,
                          core::ImageFilter::Triangle)};
  return true;
}

}  // namespace gufo::models::inkling2::vision
