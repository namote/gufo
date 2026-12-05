#ifndef GUFO_CORE_ADAPT_SESSION_ADAPTATION_HPP_
#define GUFO_CORE_ADAPT_SESSION_ADAPTATION_HPP_

// Per-session choices of the additive layer (plan/shared/survey/host.md
// section 3.2.2): which loaded LoRA adapters a request stacks, at which
// scale, and the identity that salts its cache keys.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::json {
class Value;
}

namespace gufo::adapt {

/// LoRA adapters one session may stack.
inline constexpr std::size_t kMaxSessionLoras = 4;
/// Largest |scale| a request or `--lora` may give.
inline constexpr float kMaxLoraScale = 16.0f;

/// One adapter of a request: a loaded adapter's name and its run-time
/// scale; none keeps the adapter's `--lora` default.
struct LoraChoice {
  std::string name;
  std::optional<float> scale;
  friend bool operator==(const LoraChoice&, const LoraChoice&) = default;
};

/// One adapter as the identity sees it: its file identity and scale.
struct LoraIdentity {
  std::string_view identity;  ///< LoraAdapter::identity (64 hex)
  float scale = 1.0f;
};

/// The session's identity. Without LoRA it is `directions` unchanged (the
/// abliteration settings identity, empty when OFF), so existing cache
/// entries stay valid. With LoRA: SHA-256 (64 hex) in domain
/// "gufo-session-adapt-v1" over the directions identity and each adapter's
/// identity and scale bits, in stacking order.
[[nodiscard]] std::string SessionAdaptationIdentity(
    std::string_view directions, std::span<const LoraIdentity> loras);

/// `--lora name=path[:scale]`. The text after the last ':' is the scale
/// when it parses as a number (inf and nan included, then refused);
/// otherwise it belongs to the path.
struct LoraSpec {
  std::string name;
  std::string path;
  float scale = 1.0f;
};
[[nodiscard]] std::optional<LoraSpec> ParseLoraSpec(std::string_view text,
                                                    std::string* error_msg);

/// Adapter names: [A-Za-z0-9._-], 1..64 characters.
[[nodiscard]] bool ValidLoraName(std::string_view name) noexcept;

/// A request's `lora` member: a name, an object {"name", "scale"?}, or an
/// array of either (stacked in order, at most kMaxSessionLoras, each name
/// once). Scales are finite with |scale| <= kMaxLoraScale. An empty array
/// selects none. Returns nullopt with *error_msg set on a malformed value.
[[nodiscard]] std::optional<std::vector<LoraChoice>> ParseLoraChoices(
    const json::Value& value, std::string* error_msg);

}  // namespace gufo::adapt

#endif  // GUFO_CORE_ADAPT_SESSION_ADAPTATION_HPP_
