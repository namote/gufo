#include "src/core/adapt/session_adaptation.hpp"

#include <bit>
#include <charconv>
#include <cmath>
#include <string>

#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"

namespace gufo::adapt {
namespace {

bool Fail(std::string* error_msg, std::string message) {
  if (error_msg)
    *error_msg = std::move(message);
  return false;
}

std::span<const std::uint8_t> Bytes(std::string_view s) {
  return {reinterpret_cast<const std::uint8_t*>(s.data()), s.size()};
}

std::optional<float> ParseScale(std::string_view text) {
  if (text.empty())
    return std::nullopt;
  float value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  // inf and nan parse as numbers: a scale, refused by ScaleInRange.
  if (error != std::errc{} || end != text.data() + text.size())
    return std::nullopt;
  return value;
}

bool ScaleInRange(float scale) {
  return std::isfinite(scale) && std::fabs(scale) <= kMaxLoraScale;
}

}  // namespace

std::string SessionAdaptationIdentity(std::string_view directions,
                                      std::span<const LoraIdentity> loras) {
  if (loras.empty())
    return std::string(directions);
  crypto::Sha256Hasher hash;
  const std::string head =
      "gufo-session-adapt-v1\ndirections=" + std::string(directions) + "\n";
  hash.Update(Bytes(head));
  for (const auto& lora : loras) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(lora.scale);
    const std::string line = "lora=" + std::string(lora.identity) + ":" +
                             std::to_string(bits) + "\n";
    hash.Update(Bytes(line));
  }
  return hash.FinishHex();
}

bool ValidLoraName(std::string_view name) noexcept {
  if (name.empty() || name.size() > 64)
    return false;
  for (const char c : name)
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
          (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-'))
      return false;
  return true;
}

std::optional<LoraSpec> ParseLoraSpec(std::string_view text,
                                      std::string* error_msg) {
  const auto eq = text.find('=');
  if (eq == std::string_view::npos) {
    Fail(error_msg,
         "--lora expects name=path[:scale], got '" + std::string(text) + "'");
    return std::nullopt;
  }
  LoraSpec spec;
  spec.name = std::string(text.substr(0, eq));
  std::string_view rest = text.substr(eq + 1);
  if (!ValidLoraName(spec.name)) {
    Fail(error_msg, "--lora name '" + spec.name +
                        "' must be 1-64 characters of [A-Za-z0-9._-]");
    return std::nullopt;
  }
  if (const auto colon = rest.rfind(':'); colon != std::string_view::npos) {
    if (const auto scale = ParseScale(rest.substr(colon + 1))) {
      spec.scale = *scale;
      rest = rest.substr(0, colon);
    }
  }
  if (rest.empty()) {
    Fail(error_msg, "--lora " + spec.name + " has an empty path");
    return std::nullopt;
  }
  if (!ScaleInRange(spec.scale)) {
    Fail(error_msg, "--lora " + spec.name +
                        " scale must be finite with "
                        "|scale| <= 16");
    return std::nullopt;
  }
  spec.path = std::string(rest);
  return spec;
}

std::optional<std::vector<LoraChoice>> ParseLoraChoices(
    const json::Value& value, std::string* error_msg) {
  std::vector<LoraChoice> out;
  const auto one = [&](const json::Value& item) {
    LoraChoice choice;
    if (item.is_string()) {
      choice.name = item.str();
    } else if (item.is_object()) {
      for (const auto& [key, ignored] : item.members())
        if (key != "name" && key != "scale")
          return Fail(error_msg, "unsupported lora member: " + key);
      const auto* name = item.find("name");
      if (!name || !name->is_string())
        return Fail(error_msg, "'lora.name' must be a string");
      choice.name = name->str();
      if (const auto* scale = item.find("scale")) {
        if (!scale->is_number())
          return Fail(error_msg, "'lora.scale' must be a number");
        choice.scale = static_cast<float>(scale->as_double());
        if (!ScaleInRange(*choice.scale) ||
            std::fabs(scale->as_double()) > kMaxLoraScale)
          return Fail(error_msg,
                      "'lora.scale' must be finite with |scale| <= 16");
      }
    } else {
      return Fail(error_msg,
                  "'lora' entries must be adapter names or "
                  "{\"name\", \"scale\"} objects");
    }
    if (!ValidLoraName(choice.name))
      return Fail(error_msg, "invalid lora adapter name '" + choice.name + "'");
    for (const auto& seen : out)
      if (seen.name == choice.name)
        return Fail(error_msg,
                    "lora adapter '" + choice.name + "' is named twice");
    out.push_back(std::move(choice));
    return true;
  };
  if (value.is_array()) {
    if (value.size() > kMaxSessionLoras) {
      Fail(error_msg, "'lora' stacks at most " +
                          std::to_string(kMaxSessionLoras) + " adapters");
      return std::nullopt;
    }
    for (const auto& item : value.items())
      if (!one(item))
        return std::nullopt;
    return out;
  }
  if (!one(value))
    return std::nullopt;
  return out;
}

}  // namespace gufo::adapt
