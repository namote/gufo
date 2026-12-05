#include "src/cli/kv_cache_type.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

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
  // --recurrent-state: fp32 for every model with recurrent state, fp16 and
  // bf16 where the runtime stores them; a model without recurrent state
  // takes no value.
  bool recurrent;
  bool recurrent_fp16;
  bool recurrent_bf16;
};

// Qwen3.8-27B: KVarN k4v2 by default (DefaultKvCacheType); fp16 stays the
// QwenExecutionPolicy::Production() storage that explicit fp16 selects.
// Flash-Next: __half k_cache/v_cache by default, KVarN k4v4 on request
// (qwen4exp ModelOptions::kvarn,
// plan/exl3/archive/F1-KVARN-DESIGN.md). DeepSeek V4 Flash: E4M3 FP8 KV
// (ds4_rocm_fp8_kv.hip.hpp).
constexpr TextModelKv kTextModels[] = {
    // Qwen3.8-27B also takes the rejected bf16 recurrent route.
    {"qwen35", "Qwen3.8-27B", "FP16", true, true, true, false, false,
     KvCacheType::kKvarnK4V2, true, true, true},
    {"qwen4exp", "Qwen3.8-Flash-Next", "FP16", true, false, true, true, true,
     KvCacheType::kFp16, true, true, false},
    {"deepseek4", "DeepSeek V4 Flash", "FP8", false, false, false, false, false,
     KvCacheType::kFp16, false, false, false},
    // Inkling 2 Mini: KVarN k6v6 for the global visits by default (I8: +0.000
    // KL on decode, +0.004 on prefill at 9k against fp16, the same speed, 2.5x
    // smaller checkpoints; plan/inkling2/I8-RESULTS.md D-I5-1); fp16, k4v2 and
    // k4v4 on request (src/models/inkling2/kvarn_layout.hpp,
    // plan/inkling2/I5-DESIGN.md).
    {"inkling2_loop", "Inkling 2 Mini", "FP16", true, true, true, true, false,
     KvCacheType::kKvarnK6V6, false, false, false},
};

TextModelKv FindTextModel(std::string_view architecture) {
  for (const auto& model : kTextModels) {
    if (model.architecture == architecture)
      return model;
  }
  TextModelKv unknown{};
  unknown.architecture = architecture;
  unknown.default_type = KvCacheType::kFp16;
  return unknown;
}

std::string TextModelName(const TextModelKv& model) {
  return model.name.empty()
             ? "architecture '" + std::string(model.architecture) + "'"
             : std::string(model.name);
}

// "a", "a and b", "a, b and c".
std::string JoinAlternatives(const std::vector<std::string_view>& values) {
  std::string joined;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0)
      joined += i + 1 == values.size() ? " and " : ", ";
    joined += values[i];
  }
  return joined;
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
  switch (type) {
    case KvCacheType::kFp16:
      return "fp16";
    case KvCacheType::kKvarnK4V2:
      return "kvarn-k4v2";
    case KvCacheType::kKvarnK4V4:
      return "kvarn-k4v4";
    case KvCacheType::kKvarnK6V6:
      return "kvarn-k6v6";
    case KvCacheType::kKvarnK8V8:
      return "kvarn-k8v8";
  }
  return "invalid";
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
      std::vector<std::string_view> accepts;
      for (const auto& [type, takes] :
           {std::pair{KvCacheType::kFp16, model.fp16},
            std::pair{KvCacheType::kKvarnK4V2, model.k4v2},
            std::pair{KvCacheType::kKvarnK4V4, model.k4v4},
            std::pair{KvCacheType::kKvarnK6V6, model.k6v6},
            std::pair{KvCacheType::kKvarnK8V8, model.k8v8}}) {
        if (takes)
          accepts.push_back(KvCacheTypeName(type));
      }
      *error = "--kv-cache-type " + std::string(KvCacheTypeName(*requested)) +
               " is not supported by " + TextModelName(model) + "; its KV " +
               "cache is " + std::string(model.kv_storage) + ", so it " +
               "accepts " + (accepts.size() == 1 ? "only " : "") +
               JoinAlternatives(accepts);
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

std::string_view RecurrentStateTypeName(RecurrentStateType type) noexcept {
  switch (type) {
    case RecurrentStateType::kFp32:
      return "fp32";
    case RecurrentStateType::kFp16:
      return "fp16";
    case RecurrentStateType::kBf16:
      return "bf16";
  }
  return "invalid";
}

std::optional<RecurrentStateType> ParseRecurrentState(
    std::string_view value) noexcept {
  for (const auto type : {RecurrentStateType::kFp32, RecurrentStateType::kFp16,
                          RecurrentStateType::kBf16}) {
    if (value == RecurrentStateTypeName(type))
      return type;
  }
  return std::nullopt;
}

void RegisterRecurrentStateOption(ArgParser& parser,
                                  std::optional<RecurrentStateType>* target,
                                  std::string_view group) {
  parser.AddCustomOption(
      "", "--recurrent-state", "TYPE",
      "GDN/DeltaNet recurrent state storage (Qwen3.8-27B, Flash-Next): fp32, "
      "or fp16 (FP32 arithmetic, rounded once per pass on store); "
      "Qwen3.8-27B also takes the rejected bf16 route (default: fp32)",
      group,
      [target](std::string_view, std::string_view value, std::string* error) {
        const auto type = ParseRecurrentState(value);
        if (!type) {
          if (error != nullptr)
            *error = "--recurrent-state must be fp32, fp16 or bf16";
          return false;
        }
        *target = type;
        return true;
      });
}

bool ResolveRecurrentState(std::string_view architecture,
                           std::optional<RecurrentStateType> requested,
                           RecurrentStateType* resolved, std::string* error) {
  *resolved = RecurrentStateType::kFp32;
  if (!requested)
    return true;
  const auto model = FindTextModel(architecture);
  bool accepted = false;
  switch (*requested) {
    case RecurrentStateType::kFp32:
      accepted = model.recurrent;
      break;
    case RecurrentStateType::kFp16:
      accepted = model.recurrent_fp16;
      break;
    case RecurrentStateType::kBf16:
      accepted = model.recurrent_bf16;
      break;
  }
  if (accepted) {
    *resolved = *requested;
    return true;
  }
  if (error != nullptr) {
    if (!model.recurrent) {
      *error = TextModelName(model) +
               " does not take --recurrent-state (it has no recurrent state)";
    } else {
      std::vector<std::string_view> accepts{"fp32"};
      if (model.recurrent_fp16)
        accepts.push_back("fp16");
      if (model.recurrent_bf16)
        accepts.push_back("bf16");
      *error = "--recurrent-state " +
               std::string(RecurrentStateTypeName(*requested)) +
               " is not supported by " + TextModelName(model) +
               "; it accepts " + JoinAlternatives(accepts);
    }
  }
  return false;
}

}  // namespace gufo::cli
