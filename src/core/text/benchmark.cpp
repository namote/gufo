#include "src/core/text/benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "src/core/quant/exl3/layout.hpp"

namespace gufo::bench {
double ArtifactSizeGiB(const core::GgufReader& reader) {
  const auto bytes =
      reader.GetSize()
          ? reader.GetSize()
          : reader.GetMetadataUint64(quant::exl3::kSourceBytesKey).value_or(0);
  return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

Stats ComputeStats(const std::vector<double>& values) {
  if (values.empty()) {
    return {.mean = 0.0, .stddev = 0.0};
  }
  const double sum = std::accumulate(values.begin(), values.end(), 0.0);
  const double mean = sum / static_cast<double>(values.size());
  if (values.size() <= 1) {
    return {.mean = mean, .stddev = 0.0};
  }
  double sq_sum = 0.0;
  for (const double v : values) {
    sq_sum += (v - mean) * (v - mean);
  }
  const double variance = sq_sum / static_cast<double>(values.size() - 1);
  return {.mean = mean, .stddev = std::sqrt(variance)};
}

std::string MakeTestName(std::string_view prefix, std::size_t count,
                         std::size_t depth) {
  std::string result = std::string(prefix) + std::to_string(count);
  if (depth > 0) {
    result += " @ d" + std::to_string(depth);
  }
  return result;
}

std::uint32_t Workload::Context(bool guard_row) const {
  const auto largest = [](const auto& sizes) -> std::uint64_t {
    return sizes.empty() ? 0 : *std::ranges::max_element(sizes);
  };
  const auto depth = largest(n_depths), pp = largest(n_prompts),
             tg = largest(n_gens);
  const auto limit = std::numeric_limits<std::uint32_t>::max();
  if (std::max({depth, pp, tg, std::uint64_t(validate_prefill_tokens)}) > limit)
    throw std::length_error("benchmark workload exceeds the context range");
  const auto required =
      guard_row
          ? std::max({depth + pp, std::max<std::uint64_t>(depth, 16) + tg,
                      std::uint64_t(validate_prefill_tokens)}) +
                1
          : depth + std::max({pp, tg, std::uint64_t(validate_prefill_tokens)});
  if (required > limit)
    throw std::length_error("benchmark workload exceeds the context range");
  return static_cast<std::uint32_t>(std::max<std::uint64_t>(4096, required));
}
}  // namespace gufo::bench
