#ifndef GUFO_CLI_KV_CACHE_TYPE_HPP_
#define GUFO_CLI_KV_CACHE_TYPE_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "src/cli/arg_parser.hpp"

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
/// empty when the model's KV is not one of these types (unknown models).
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

/// GDN/DeltaNet recurrent state storage selected by `--recurrent-state`.
enum class RecurrentStateType : std::uint8_t {
  kFp32,
  kFp16,
  kBf16,
};

[[nodiscard]] std::string_view RecurrentStateTypeName(
    RecurrentStateType type) noexcept;

/// Parses a `--recurrent-state` value: fp32, fp16 or bf16.
[[nodiscard]] std::optional<RecurrentStateType> ParseRecurrentState(
    std::string_view value) noexcept;

/// Registers `--recurrent-state` (GDN/DeltaNet state storage); an absent
/// option leaves `*target` empty, which stores fp32.
void RegisterRecurrentStateOption(ArgParser& parser,
                                  std::optional<RecurrentStateType>* target,
                                  std::string_view group);

/// Resolves the recurrent state storage for a GGUF architecture into
/// `*resolved` (fp32 when absent). Qwen3.8-27B takes fp32, fp16 and bf16;
/// Flash-Next fp32 and fp16. Other models refuse an explicit value: they
/// have no recurrent state. There is no fallback.
[[nodiscard]] bool ResolveRecurrentState(
    std::string_view architecture, std::optional<RecurrentStateType> requested,
    RecurrentStateType* resolved, std::string* error);

}  // namespace gufo::cli

#endif  // GUFO_CLI_KV_CACHE_TYPE_HPP_
