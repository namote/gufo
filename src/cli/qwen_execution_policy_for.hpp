#ifndef GUFO_CLI_QWEN_EXECUTION_POLICY_FOR_HPP_
#define GUFO_CLI_QWEN_EXECUTION_POLICY_FOR_HPP_

#include <optional>

#include "src/cli/kv_cache_type.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"

namespace gufo::cli {

/// Qwen3.8-27B executor storage for a resolved type; throws
/// std::invalid_argument for a type it does not store.
[[nodiscard]] hip::QwenKvCacheStorage QwenKvCacheStorageFor(KvCacheType type);

/// Qwen executor storage for a resolved `--recurrent-state` type.
[[nodiscard]] hip::QwenRecurrentStateStorage QwenRecurrentStateStorageFor(
    RecurrentStateType type) noexcept;

/// Production Qwen3.8-27B policy with the resolved KV and recurrent state
/// storage; fp16 KV (or an empty type) with fp32 state is exactly
/// QwenExecutionPolicy::Production().
[[nodiscard]] hip::QwenExecutionPolicy QwenExecutionPolicyFor(
    std::optional<KvCacheType> type,
    RecurrentStateType recurrent = RecurrentStateType::kFp32);

}  // namespace gufo::cli

#endif  // GUFO_CLI_QWEN_EXECUTION_POLICY_FOR_HPP_
