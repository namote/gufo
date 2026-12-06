#include "src/core/media/synthesis.hpp"

#include <cmath>
namespace gufo::media {
bool ValidSamplingOptions(const SamplingOptions& options) {
  const auto temperature = [](float value) {
    return std::isfinite(value) && value > 0.0F;
  };
  const auto top_p = [](float value) {
    return std::isfinite(value) && value > 0.0F && value <= 1.0F;
  };
  return temperature(options.temperature) &&
         temperature(options.predictor_temperature) &&
         temperature(options.repetition_penalty) && top_p(options.top_p) &&
         top_p(options.predictor_top_p);
}
}  // namespace gufo::media
