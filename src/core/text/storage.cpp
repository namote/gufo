#include <stdexcept>
#include <utility>
#include <vector>

#include "src/core/text/model_registry.hpp"

namespace gufo::cli {
namespace {

TextModelKv FindTextModel(std::string_view architecture) {
  if (const auto* entry = server::FindTextModelFactory(architecture))
    return entry->storage;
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

std::optional<KvCacheType> DefaultKvCacheType(
    std::string_view architecture) noexcept {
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

int SymmetricKvBits(std::optional<KvCacheType> type) {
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
      throw std::invalid_argument(
          "asymmetric KV format has no common bit width");
  }
}

}  // namespace gufo::cli
