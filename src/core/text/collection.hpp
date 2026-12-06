#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"

namespace gufo::server {

enum class CollectionMode : std::uint8_t { kCollect, kAnswers, kSegments };

/// "collect", "answers" or "segments"; nullopt for anything else.
[[nodiscard]] std::optional<CollectionMode> ParseCollectionMode(
    std::string_view name) noexcept;
[[nodiscard]] std::string_view CollectionModeName(CollectionMode mode) noexcept;
/// Checks one input record as collect.cpp does (id characters, group, pair,
/// text, answer, thinking, segments and select), and that every record has
/// the `split` of the first (`*split` empty before the first). Throws
/// std::invalid_argument naming what is wrong.
void ValidateCollectionRecord(CollectionMode mode, const json::Value& record,
                              std::string* split);

/// A record framed and tokenized: the prompt (thinking off for answers,
/// thinking on for segments, the record's `thinking` for collect; medium
/// effort) and, for answers and segments, the teacher-forced tokens.
struct CollectionPlan {
  std::vector<std::int32_t> prompt;
  std::vector<std::int32_t> answer;
  /// Segments: which answer rows (row j predicts answer token j) are
  /// averaged; empty otherwise.
  std::vector<bool> selected;
  std::size_t selected_rows{0};
};

/// What the manifest records about the model and binary that collected.
struct CollectionModelIdentity {
  std::string model_identity;
  std::string device_code;
  std::string executable_sha256;
  std::uint32_t hidden{0};
  std::uint32_t layers{0};
  /// The longest session the server can make (its context); zero leaves
  /// every mode's collect.cpp context.
  std::uint32_t max_context{0};
  /// Server settings whose arithmetic differs from collect.cpp's (KVarN K/V,
  /// a non-default HC mode, YaRN, a short context); empty when none does.
  std::vector<std::string> deviations;
};

struct CollectionRecipe {
  std::uint32_t context;
  std::string_view prompt_template, readout;
};

/// Model side of an activation collection job.
class CollectionRunner {
public:
  virtual ~CollectionRunner() = default;
  [[nodiscard]] virtual CollectionRecipe Recipe(CollectionMode mode) const = 0;
  [[nodiscard]] virtual CollectionModelIdentity Identity() const = 0;
  /// Frames and tokenizes a validated record
  /// (PlanCollectionRecord). Throws
  /// std::invalid_argument when the record cannot run.
  [[nodiscard]] virtual CollectionPlan Plan(
      CollectionMode mode, const json::Value& record) const = 0;
  /// Runs one record's passes as low-priority work and returns its
  /// [layers][hidden] readout; nullopt once `cancelled` returns true.
  /// `step` reports what the record waits for. Throws on failure.
  [[nodiscard]] virtual std::optional<std::vector<float>> Run(
      CollectionMode mode, const CollectionPlan& plan,
      const std::function<bool()>& cancelled,
      const std::function<void(std::string)>& step) = 0;
  /// Frees what a job held (its session) after its last record.
  virtual void Release() {}
};

}  // namespace gufo::server
