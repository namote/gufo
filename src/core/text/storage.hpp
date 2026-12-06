#ifndef GUFO_CORE_TEXT_STORAGE_HPP_
#define GUFO_CORE_TEXT_STORAGE_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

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

/// Bits in each compressed K/V entry, or zero for floating-point storage.
int SymmetricKvBits(std::optional<KvCacheType>);

struct TextModelKv {
  std::string_view architecture;
  std::string_view name;
  std::string_view kv_storage;  // Empty: no text runtime in this build.
  bool fp16;
  bool k4v2;
  bool k4v4;
  bool k6v6;
  bool k8v8;
  // the type without --kv-cache-type (FP16-KV models; others keep their own)
  KvCacheType default_type;
  // --recurrent-state: fp32 for every model with recurrent state, fp16 and
  // bf16 where the runtime stores them; a model without recurrent state
  // takes no value.
  bool recurrent;
  bool recurrent_fp16;
  bool recurrent_bf16;
};

/// Resolves the recurrent state storage for a GGUF architecture into
/// `*resolved` (fp32 when absent). The registry declares the supported types.
/// Models without recurrent state reject an explicit value.
[[nodiscard]] bool ResolveRecurrentState(
    std::string_view architecture, std::optional<RecurrentStateType> requested,
    RecurrentStateType* resolved, std::string* error);

}  // namespace gufo::cli

#endif  // GUFO_CORE_TEXT_STORAGE_HPP_
