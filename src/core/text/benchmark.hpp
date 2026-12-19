#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"

namespace gufo::server {
class TextModelRunner;
class TextRunnerState;
}  // namespace gufo::server

namespace gufo::bench {
inline constexpr std::string_view kPattern =
    "The quick brown fox jumps over the lazy dog. "
    "Strix Halo executes this deterministic benchmark sequence. ";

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
bool ValidatePrefill(std::span<const float> reference,
                     std::span<const float> candidate, std::size_t tokens);

class Table {
public:
  Table(std::string_view model, double size_gib, std::string_view backend);
  void Print(std::string_view test, const Stats& stats) const;

private:
  std::string model_, size_, backend_;
};

/// Exercise the serving runner in one local slot without retaining snapshots.
/// Finish queued state updates and return the current logits at each timed
/// boundary. Only validation consumes the returned view.
using FinishPass = std::span<const float> (*)(server::TextRunnerState&);
int RunText(const server::TextModelRunner& runner, const Workload& options,
            FinishPass finish, double size_gib, std::string_view backend);
}  // namespace gufo::bench
