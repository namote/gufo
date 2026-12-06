#ifndef GUFO_MODELS_QWEN_HIP_EXECUTION_POLICY_HPP_
#define GUFO_MODELS_QWEN_HIP_EXECUTION_POLICY_HPP_

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "src/core/text/storage.hpp"

namespace gufo::hip {

// Values are serialized in compact snapshots: append, never renumber.
enum class QwenKvCacheStorage : std::uint8_t {
  kFp32,
  kFp16,
  // KVarN: Hadamard-rotated, normalized 4-bit keys with 2- or 4-bit values.
  kKvarnK4V2,
  kKvarnK4V4,
};

/// Canonical name: `--kv-cache-type` values, plus the fp32 operator reference.
[[nodiscard]] constexpr std::string_view QwenKvCacheStorageName(
    QwenKvCacheStorage storage) noexcept {
  switch (storage) {
    case QwenKvCacheStorage::kFp32:
      return "fp32";
    case QwenKvCacheStorage::kFp16:
      return "fp16";
    case QwenKvCacheStorage::kKvarnK4V2:
      return "kvarn-k4v2";
    case QwenKvCacheStorage::kKvarnK4V4:
      return "kvarn-k4v4";
  }
  return "invalid";
}

// DeltaNet state matrix storage. Updates and reductions stay FP32; compact
// storage rounds once per pass when the state is stored. Values are
// serialized in compact snapshots: append, never renumber.
enum class QwenRecurrentStateStorage : std::uint8_t {
  kFp32,
  kBf16,
  // FP16 saturated to +-65504 on store (exllamav3 0244652).
  kFp16,
};

[[nodiscard]] constexpr std::size_t QwenRecurrentStateElementBytes(
    QwenRecurrentStateStorage storage) noexcept {
  return storage == QwenRecurrentStateStorage::kFp32 ? sizeof(float)
                                                     : sizeof(std::uint16_t);
}

/// Canonical name: `--recurrent-state` values.
[[nodiscard]] constexpr std::string_view QwenRecurrentStateStorageName(
    QwenRecurrentStateStorage storage) noexcept {
  switch (storage) {
    case QwenRecurrentStateStorage::kFp32:
      return "fp32";
    case QwenRecurrentStateStorage::kBf16:
      return "bf16";
    case QwenRecurrentStateStorage::kFp16:
      return "fp16";
  }
  return "invalid";
}

/// Immutable route policy for one Qwen GPU executor. Resolve this before HIP
/// graph capture. Alternate storage is used by independent operator controls.
enum class QwenExecutionMode : std::uint8_t {
  kDecode,
  kPrefill,
};

struct QwenExecutionPolicy {
  bool fuse_qk_norm_rope_kv{true};
  QwenKvCacheStorage kv_cache_storage{QwenKvCacheStorage::kFp16};
  QwenRecurrentStateStorage recurrent_state_storage{
      QwenRecurrentStateStorage::kFp32};

  [[nodiscard]] static constexpr QwenExecutionPolicy Production() noexcept {
    return {};
  }

  [[nodiscard]] constexpr bool UsesFp16AttentionKv() const noexcept {
    return kv_cache_storage == QwenKvCacheStorage::kFp16;
  }

  [[nodiscard]] constexpr bool UsesBf16RecurrentState() const noexcept {
    return recurrent_state_storage == QwenRecurrentStateStorage::kBf16;
  }

  [[nodiscard]] constexpr bool UsesFp16RecurrentState() const noexcept {
    return recurrent_state_storage == QwenRecurrentStateStorage::kFp16;
  }

  [[nodiscard]] constexpr bool UsesKvarnAttentionKv() const noexcept {
    return kv_cache_storage == QwenKvCacheStorage::kKvarnK4V2 ||
           kv_cache_storage == QwenKvCacheStorage::kKvarnK4V4;
  }

  /// KVarN variant: 0 for FP16/FP32 rows, 1 for K4V2, 2 for K4V4.
  [[nodiscard]] constexpr std::uint64_t KvarnVariant() const noexcept {
    return kv_cache_storage == QwenKvCacheStorage::kKvarnK4V2   ? 1U
           : kv_cache_storage == QwenKvCacheStorage::kKvarnK4V4 ? 2U
                                                                : 0U;
  }

  /// Stable bit fingerprint suitable for telemetry and graph-cache identity.
  /// FP16 and FP32 keep their earlier values; KVarN adds bits 10-11 and
  /// FP16 recurrent state bit 12.
  [[nodiscard]] constexpr std::uint64_t Fingerprint() const noexcept {
    return (static_cast<std::uint64_t>(fuse_qk_norm_rope_kv) << 0U) |
           (static_cast<std::uint64_t>(UsesFp16AttentionKv()) << 8U) |
           (static_cast<std::uint64_t>(UsesBf16RecurrentState()) << 9U) |
           (KvarnVariant() << 10U) |
           (static_cast<std::uint64_t>(UsesFp16RecurrentState()) << 12U);
  }
};

/// Why a Qwen GPU executor cannot run `policy`; empty when it can. Every
/// executor and model load refuses through this one check.
[[nodiscard]] constexpr std::string_view QwenExecutionPolicyUnsupportedReason(
    const QwenExecutionPolicy& policy) noexcept {
  if (policy.kv_cache_storage > QwenKvCacheStorage::kKvarnK4V4)
    return "Qwen KV cache storage is invalid";
  if (policy.recurrent_state_storage > QwenRecurrentStateStorage::kFp16)
    return "Qwen recurrent state storage is invalid";
  return {};
}

/// Why a continuation layout (the prefix cache, checkpoints and the server
/// built on them) cannot hold `policy`'s state; empty when it can. Every
/// executable storage has one: KVarN keeps its group records as rows and
/// its FP16 sink and tail as private state (continuation_layout.cpp).
[[nodiscard]] constexpr std::string_view QwenContinuationUnsupportedReason(
    const QwenExecutionPolicy& policy) noexcept {
  return QwenExecutionPolicyUnsupportedReason(policy);
}

/// Resolved route decisions for one layer invocation. This record is pure data
/// so policy selection can be tested independently from HIP launches.
struct QwenLayerRoutePlan {
  QwenExecutionMode mode{QwenExecutionMode::kDecode};
  bool full_attention{false};
  bool fuse_qk_norm_rope_kv{false};

  [[nodiscard]] constexpr std::uint64_t Fingerprint() const noexcept {
    return (static_cast<std::uint64_t>(mode == QwenExecutionMode::kPrefill)
            << 0U) |
           (static_cast<std::uint64_t>(full_attention) << 1U) |
           (static_cast<std::uint64_t>(fuse_qk_norm_rope_kv) << 2U);
  }
};

enum class QwenRouteRejection : std::uint32_t {
  kNone = 0,
  kQkNormRopeKvRequiresAttention = 1U << 0U,
};

[[nodiscard]] constexpr QwenRouteRejection operator|(
    QwenRouteRejection lhs, QwenRouteRejection rhs) noexcept {
  return static_cast<QwenRouteRejection>(static_cast<std::uint32_t>(lhs) |
                                         static_cast<std::uint32_t>(rhs));
}

constexpr QwenRouteRejection& operator|=(QwenRouteRejection& lhs,
                                         QwenRouteRejection rhs) noexcept {
  lhs = lhs | rhs;
  return lhs;
}

[[nodiscard]] constexpr bool HasQwenRouteRejection(
    QwenRouteRejection reasons, QwenRouteRejection reason) noexcept {
  return (static_cast<std::uint32_t>(reasons) &
          static_cast<std::uint32_t>(reason)) != 0U;
}

struct QwenLayerRouteResolution {
  QwenLayerRoutePlan plan;
  QwenRouteRejection rejected{QwenRouteRejection::kNone};
};

[[nodiscard]] constexpr QwenLayerRouteResolution
ResolveQwenLayerRouteWithReasons(const QwenExecutionPolicy& policy,
                                 QwenExecutionMode mode,
                                 bool full_attention) noexcept {
  const auto rejected = policy.fuse_qk_norm_rope_kv && !full_attention
                            ? QwenRouteRejection::kQkNormRopeKvRequiresAttention
                            : QwenRouteRejection::kNone;
  return {
      .plan =
          {
              .mode = mode,
              .full_attention = full_attention,
              .fuse_qk_norm_rope_kv =
                  full_attention && policy.fuse_qk_norm_rope_kv,
          },
      .rejected = rejected,
  };
}

[[nodiscard]] constexpr QwenLayerRoutePlan ResolveQwenLayerRoute(
    const QwenExecutionPolicy& policy, QwenExecutionMode mode,
    bool full_attention) noexcept {
  return ResolveQwenLayerRouteWithReasons(policy, mode, full_attention).plan;
}

/// FNV-1a-style composition helpers for a deterministic executor-local graph
/// workload identity. Callers add configuration fields and resolved route
/// fingerprints; raw addresses must never participate.
[[nodiscard]] constexpr std::uint64_t
BeginQwenGraphWorkloadIdentity() noexcept {
  return 14695981039346656037ULL;
}

[[nodiscard]] constexpr std::uint64_t ExtendQwenGraphWorkloadIdentity(
    std::uint64_t identity, std::uint64_t value) noexcept {
  return (identity ^ value) * 1099511628211ULL;
}

enum class QwenGraphRejection : std::uint32_t {
  kNone = 0,
  kLogitsNotRequested = 1U << 0U,
  kSplitKAttentionRequired = 1U << 1U,
  kGraphDisabled = 1U << 3U,
};

[[nodiscard]] constexpr QwenGraphRejection operator|(
    QwenGraphRejection lhs, QwenGraphRejection rhs) noexcept {
  return static_cast<QwenGraphRejection>(static_cast<std::uint32_t>(lhs) |
                                         static_cast<std::uint32_t>(rhs));
}

constexpr QwenGraphRejection& operator|=(QwenGraphRejection& lhs,
                                         QwenGraphRejection rhs) noexcept {
  lhs = lhs | rhs;
  return lhs;
}

[[nodiscard]] constexpr bool HasQwenGraphRejection(
    QwenGraphRejection reasons, QwenGraphRejection reason) noexcept {
  return (static_cast<std::uint32_t>(reasons) &
          static_cast<std::uint32_t>(reason)) != 0U;
}

[[nodiscard]] constexpr QwenGraphRejection ResolveQwenGraphRejections(
    bool compute_logits, bool split_k_attention, bool graph_enabled) noexcept {
  QwenGraphRejection rejected = QwenGraphRejection::kNone;
  if (!compute_logits) {
    rejected |= QwenGraphRejection::kLogitsNotRequested;
  }
  if (split_k_attention) {
    rejected |= QwenGraphRejection::kSplitKAttentionRequired;
  }
  if (!graph_enabled) {
    rejected |= QwenGraphRejection::kGraphDisabled;
  }
  return rejected;
}

}  // namespace gufo::hip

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

#endif  // GUFO_MODELS_QWEN_HIP_EXECUTION_POLICY_HPP_
