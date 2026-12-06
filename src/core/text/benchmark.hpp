#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"

namespace gufo::bench {
struct Workload {
  std::vector<std::size_t> n_prompts{2048};
  std::vector<std::size_t> n_gens{128};
  std::vector<std::size_t> n_depths{0};
  std::size_t repetitions{1};
  std::size_t validate_prefill_tokens{0};
  sampling::SamplingConfig sampling{.seed = 0};
  bool verbose{};
  // Extra frontier row and untimed generation prefix required by the session.
  std::uint32_t Context(bool guard_row) const;
};
struct Stats {
  double mean{}, stddev{};
};
Stats ComputeStats(const std::vector<double>& values);
std::string MakeTestName(std::string_view prefix, std::size_t count,
                         std::size_t depth);
double ArtifactSizeGiB(const core::GgufReader& reader);
}  // namespace gufo::bench
