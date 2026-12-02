#ifndef GUFO_CLI_KV_CACHE_TYPE_HPP_
#define GUFO_CLI_KV_CACHE_TYPE_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "src/cli/arg_parser.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"

namespace gufo::cli {

/// Attention KV storage selected by `--kv-cache-type`.
enum class KvCacheType : std::uint8_t {
  kFp16,
  kKvarnK4V2,
  kKvarnK4V4,
  kKvarnK6V6,
  kKvarnK8V8,
};

/// Parses the one canonical spelling of each type.
[[nodiscard]] std::optional<KvCacheType> ParseKvCacheType(
    std::string_view value) noexcept;

[[nodiscard]] std::string_view KvCacheTypeName(KvCacheType type) noexcept;

/// Registers `--kv-cache-type`; an absent option leaves `*target` empty so
/// the model default applies.
void RegisterKvCacheTypeOption(ArgParser& parser,
                               std::optional<KvCacheType>* target,
                               std::string_view group);

/// The type used when `--kv-cache-type` is absent, by GGUF architecture;
/// empty when the model's KV is not one of these types (DeepSeek's FP8).
/// This is the only per-model default.
[[nodiscard]] std::optional<KvCacheType> DefaultKvCacheType(
    std::string_view architecture) noexcept;

/// Resolves the effective type for a GGUF architecture into `*resolved`
/// (empty: the model's own KV storage). A model accepts an explicit value
/// only when it stores attention KV that way; otherwise this returns false
/// and names the model in `*error`. There is no fallback.
[[nodiscard]] bool ResolveKvCacheType(std::string_view architecture,
                                      std::optional<KvCacheType> requested,
                                      std::optional<KvCacheType>* resolved,
                                      std::string* error);

/// Symmetric record width for a resolved Flash-Next cache, zero for FP16.
[[nodiscard]] int FlashNextKvBits(std::optional<KvCacheType> type);

/// Qwen3.8-27B executor storage for a resolved type.
[[nodiscard]] hip::QwenKvCacheStorage QwenKvCacheStorageFor(KvCacheType type);

/// Parses a `--recurrent-state` value: fp32, fp16 or bf16.
[[nodiscard]] std::optional<hip::QwenRecurrentStateStorage> ParseRecurrentState(
    std::string_view value) noexcept;

/// Registers `--recurrent-state` (GDN/DeltaNet state storage); an absent
/// option leaves `*target` empty, which stores fp32.
void RegisterRecurrentStateOption(
    ArgParser& parser, std::optional<hip::QwenRecurrentStateStorage>* target,
    std::string_view group);

/// Resolves the recurrent state storage for a GGUF architecture into
/// `*resolved` (fp32 when absent). Qwen3.8-27B takes fp32, fp16 and bf16;
/// Flash-Next fp32 and fp16. Other models refuse an explicit value: they
/// have no recurrent state. There is no fallback.
[[nodiscard]] bool ResolveRecurrentState(
    std::string_view architecture,
    std::optional<hip::QwenRecurrentStateStorage> requested,
    hip::QwenRecurrentStateStorage* resolved, std::string* error);

/// Production Qwen3.8-27B policy with the resolved KV and recurrent state
/// storage; fp16 KV (or an empty type) with fp32 state is exactly
/// QwenExecutionPolicy::Production().
[[nodiscard]] hip::QwenExecutionPolicy QwenExecutionPolicyFor(
    std::optional<KvCacheType> type, hip::QwenRecurrentStateStorage recurrent =
                                         hip::QwenRecurrentStateStorage::kFp32);

}  // namespace gufo::cli

#endif  // GUFO_CLI_KV_CACHE_TYPE_HPP_
