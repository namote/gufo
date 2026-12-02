#include "src/cli/kv_cache_type.hpp"

#include <stdexcept>

namespace gufo::cli {
namespace {

// Attention KV each text runtime stores, by GGUF architecture. A model takes
// an explicit --kv-cache-type value only when it stores KV that way.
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
};

// Qwen3.8-27B: KVarN k4v2 by default (DefaultKvCacheType); fp16 stays the
// QwenExecutionPolicy::Production() storage that explicit fp16 selects.
// Flash-Next: __half k_cache/v_cache by default, KVarN k4v4 on request
// (qwen38_flash_next ModelOptions::kvarn,
// plan/exl3/archive/F1-KVARN-DESIGN.md). DeepSeek V4 Flash: E4M3 FP8 KV
// (ds4_rocm_fp8_kv.hip.hpp).
constexpr TextModelKv kTextModels[] = {
    {"qwen35", "Qwen3.8-27B", "FP16", true, true, true, false, false,
     KvCacheType::kKvarnK4V2},
    {"qwen4exp", "Qwen3.8-Flash-Next", "FP16", true, false, true, true, true,
     KvCacheType::kFp16},
    {"deepseek4", "DeepSeek V4 Flash", "FP8", false, false, false, false, false,
     KvCacheType::kFp16},
    {"gemma4", "Gemma 4", "", false, false, false, false, false,
     KvCacheType::kFp16},
    // Inkling 2 Mini: KVarN k6v6 for the global visits by default (I8: +0.000
    // KL on decode, +0.004 on prefill at 9k against fp16, the same speed, 2.5x
    // smaller checkpoints; plan/inkling2/I8-RESULTS.md D-I5-1); fp16, k4v2 and
    // k4v4 on request (src/models/inkling2/kvarn_layout.hpp,
    // plan/inkling2/I5-DESIGN.md).
    {"inkling2_loop", "Inkling 2 Mini", "FP16", true, true, true, true, false,
     KvCacheType::kKvarnK6V6},
};

TextModelKv FindTextModel(std::string_view architecture) {
  for (const auto& model : kTextModels) {
    if (model.architecture == architecture)
      return model;
  }
  return {architecture,      {}, {}, false, false, false, false, false,
          KvCacheType::kFp16};
}

std::string TextModelName(const TextModelKv& model) {
  return model.name.empty()
             ? "architecture '" + std::string(model.architecture) + "'"
             : std::string(model.name);
}

}  // namespace

std::optional<KvCacheType> ParseKvCacheType(std::string_view value) noexcept {
  for (const auto type :
       {KvCacheType::kFp16, KvCacheType::kKvarnK4V2, KvCacheType::kKvarnK4V4,
        KvCacheType::kKvarnK6V6, KvCacheType::kKvarnK8V8}) {
    if (value == KvCacheTypeName(type))
      return type;
  }
  return std::nullopt;
}

std::string_view KvCacheTypeName(KvCacheType type) noexcept {
  if (type == KvCacheType::kKvarnK8V8)
    return "kvarn-k8v8";
  if (type == KvCacheType::kKvarnK6V6)
    return "kvarn-k6v6";
  return hip::QwenKvCacheStorageName(QwenKvCacheStorageFor(type));
}

void RegisterKvCacheTypeOption(ArgParser& parser,
                               std::optional<KvCacheType>* target,
                               std::string_view group) {
  parser.AddCustomOption(
      "", "--kv-cache-type", "TYPE",
      "Attention KV storage: fp16, kvarn-k4v2, kvarn-k4v4, kvarn-k6v6 or "
      "kvarn-k8v8, where "
      "the model "
      "stores it (default: per model; kvarn-k4v2 on Qwen3.8-27B, fp16 on "
      "Flash-Next, which also takes kvarn-k4v4, kvarn-k6v6 and kvarn-k8v8; "
      "kvarn-k6v6 "
      "on Inkling 2 Mini, which also takes fp16, kvarn-k4v2 and kvarn-k4v4)",
      group,
      [target](std::string_view, std::string_view value, std::string* error) {
        const auto type = ParseKvCacheType(value);
        if (!type) {
          if (error != nullptr)
            *error =
                "--kv-cache-type must be fp16, kvarn-k4v2, kvarn-k4v4, "
                "kvarn-k6v6 or kvarn-k8v8";
          return false;
        }
        *target = type;
        return true;
      });
}

std::optional<KvCacheType> DefaultKvCacheType(
    std::string_view architecture) noexcept {
  // Qwen3.8-27B stores KVarN k4v2 (its K1 quality/speed and K2 serving
  // gates passed), Inkling 2 Mini KVarN k6v6; Flash-Next keeps fp16.
  const auto model = FindTextModel(architecture);
  if (model.fp16)
    return model.default_type;
  return std::nullopt;
}

bool ResolveKvCacheType(std::string_view architecture,
                        std::optional<KvCacheType> requested,
                        std::optional<KvCacheType>* resolved,
                        std::string* error) {
  const auto model = FindTextModel(architecture);
  if (!requested) {
    *resolved = DefaultKvCacheType(architecture);
    return true;
  }
  const bool accepted = *requested == KvCacheType::kFp16        ? model.fp16
                        : *requested == KvCacheType::kKvarnK4V2 ? model.k4v2
                        : *requested == KvCacheType::kKvarnK4V4 ? model.k4v4
                        : *requested == KvCacheType::kKvarnK6V6 ? model.k6v6
                                                                : model.k8v8;
  if (accepted) {
    *resolved = requested;
    return true;
  }
  if (error != nullptr) {
    if (!model.fp16) {
      *error = TextModelName(model) + " does not take --kv-cache-type";
      if (!model.kv_storage.empty())
        *error += " (its KV cache is " + std::string(model.kv_storage) + ")";
    } else {
      std::string accepts = "fp16";
      if (model.k4v2)
        accepts +=
            model.k4v4 ? ", kvarn-k4v2 and kvarn-k4v4" : " and kvarn-k4v2";
      else if (model.k4v4)
        accepts += " and kvarn-k4v4";
      if (model.k6v6)
        accepts += " and kvarn-k6v6";
      if (model.k8v8)
        accepts += " and kvarn-k8v8";
      *error = "--kv-cache-type " + std::string(KvCacheTypeName(*requested)) +
               " is not supported by " + TextModelName(model) + "; its KV " +
               "cache is " + std::string(model.kv_storage) +
               ", so it accepts " +
               (model.k4v2 || model.k4v4 ? accepts : "only fp16");
    }
  }
  return false;
}

int FlashNextKvBits(std::optional<KvCacheType> type) {
  switch (type.value_or(KvCacheType::kFp16)) {
    case KvCacheType::kFp16:
      return 0;
    case KvCacheType::kKvarnK4V4:
      return 4;
    case KvCacheType::kKvarnK6V6:
      return 6;
    case KvCacheType::kKvarnK8V8:
      return 8;
    default:
      throw std::invalid_argument("unsupported Flash-Next KV format");
  }
}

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

std::optional<hip::QwenRecurrentStateStorage> ParseRecurrentState(
    std::string_view value) noexcept {
  using Storage = hip::QwenRecurrentStateStorage;
  for (const auto storage : {Storage::kFp32, Storage::kFp16, Storage::kBf16}) {
    if (value == hip::QwenRecurrentStateStorageName(storage))
      return storage;
  }
  return std::nullopt;
}

void RegisterRecurrentStateOption(
    ArgParser& parser, std::optional<hip::QwenRecurrentStateStorage>* target,
    std::string_view group) {
  parser.AddCustomOption(
      "", "--recurrent-state", "TYPE",
      "GDN/DeltaNet recurrent state storage (Qwen3.8-27B, Flash-Next): fp32, "
      "or fp16 (FP32 arithmetic, rounded once per pass on store); "
      "Qwen3.8-27B also takes the rejected bf16 route (default: fp32)",
      group,
      [target](std::string_view, std::string_view value, std::string* error) {
        const auto storage = ParseRecurrentState(value);
        if (!storage) {
          if (error != nullptr)
            *error = "--recurrent-state must be fp32, fp16 or bf16";
          return false;
        }
        *target = storage;
        return true;
      });
}

bool ResolveRecurrentState(
    std::string_view architecture,
    std::optional<hip::QwenRecurrentStateStorage> requested,
    hip::QwenRecurrentStateStorage* resolved, std::string* error) {
  using Storage = hip::QwenRecurrentStateStorage;
  *resolved = Storage::kFp32;
  if (!requested)
    return true;
  const auto model = FindTextModel(architecture);
  const bool accepted =
      architecture == "qwen35" ||
      (architecture == "qwen4exp" && *requested != Storage::kBf16);
  if (accepted) {
    *resolved = *requested;
    return true;
  }
  if (error != nullptr) {
    *error =
        architecture == "qwen4exp"
            ? "--recurrent-state " +
                  std::string(hip::QwenRecurrentStateStorageName(*requested)) +
                  " is not supported by Qwen3.8-Flash-Next; it accepts "
                  "fp32 and fp16"
            : TextModelName(model) +
                  " does not take --recurrent-state (it has no "
                  "recurrent state)";
  }
  return false;
}

hip::QwenExecutionPolicy QwenExecutionPolicyFor(
    std::optional<KvCacheType> type, hip::QwenRecurrentStateStorage recurrent) {
  auto policy = hip::QwenExecutionPolicy::Production();
  if (type)
    policy.kv_cache_storage = QwenKvCacheStorageFor(*type);
  policy.recurrent_state_storage = recurrent;
  return policy;
}

}  // namespace gufo::cli
