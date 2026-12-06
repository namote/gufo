#include <stdexcept>

#include "src/models/qwen/hip/execution_policy.hpp"

namespace gufo::cli {

hip::QwenKvCacheStorage QwenKvCacheStorageFor(KvCacheType type) {
  switch (type) {
    case KvCacheType::kFp16:
      return hip::QwenKvCacheStorage::kFp16;
    case KvCacheType::kKvarnK4V2:
      return hip::QwenKvCacheStorage::kKvarnK4V2;
    case KvCacheType::kKvarnK4V4:
      return hip::QwenKvCacheStorage::kKvarnK4V4;
    case KvCacheType::kKvarnK6V6:
    case KvCacheType::kKvarnK8V8:
      throw std::invalid_argument("unsupported Qwen3.8-27B KV format");
  }
  return hip::QwenKvCacheStorage::kFp16;
}

hip::QwenRecurrentStateStorage QwenRecurrentStateStorageFor(
    RecurrentStateType type) noexcept {
  switch (type) {
    case RecurrentStateType::kFp32:
      return hip::QwenRecurrentStateStorage::kFp32;
    case RecurrentStateType::kFp16:
      return hip::QwenRecurrentStateStorage::kFp16;
    case RecurrentStateType::kBf16:
      return hip::QwenRecurrentStateStorage::kBf16;
  }
  return hip::QwenRecurrentStateStorage::kFp32;
}

hip::QwenExecutionPolicy QwenExecutionPolicyFor(std::optional<KvCacheType> type,
                                                RecurrentStateType recurrent) {
  auto policy = hip::QwenExecutionPolicy::Production();
  if (type)
    policy.kv_cache_storage = QwenKvCacheStorageFor(*type);
  policy.recurrent_state_storage = QwenRecurrentStateStorageFor(recurrent);
  return policy;
}

}  // namespace gufo::cli
