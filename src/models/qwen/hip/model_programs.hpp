#pragma once

#include <memory>
#include <mutex>

#include "src/models/qwen/launch_plan.hpp"

namespace gufo::hip {

struct QwenExl3Groups {
  bool attention{}, gate_up{}, mlp{};
};

// The resident weights own these programs for every executor with the same
// policy and available kernel workspaces. They contain no session buffers.
struct QwenPassPrograms {
  struct Decode;
  struct Prompt;
  struct Batch;
  std::shared_ptr<const Decode> decode;
  std::shared_ptr<const Prompt> prompt;
  std::shared_ptr<const Batch> batch;
  std::vector<QwenExl3Groups> exl3;
  std::size_t split_k_threshold{};
  models::qwen::TextProgram carry[2], replay[2];
};

struct QwenProgramKey {
  std::uint64_t policy;
  std::size_t exl3_input_elements;
  std::size_t exl3_prefill_rows;
  bool kv_f16, ssm_split_scratch;
  auto operator<=>(const QwenProgramKey&) const = default;
};

class QwenModelPrograms {
public:
  template<class Build>
  const QwenPassPrograms& Get(QwenProgramKey key, Build build) const {
    std::lock_guard lock(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end())
      return it->second;
    // Publish all three passes together, only after every family has bound.
    return entries_.emplace(key, build()).first->second;
  }

private:
  mutable std::map<QwenProgramKey, QwenPassPrograms> entries_;
  mutable std::mutex mutex_;
};

}  // namespace gufo::hip
