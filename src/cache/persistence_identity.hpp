#ifndef GUFO_SERVER_PERSISTENCE_IDENTITY_HPP_
#define GUFO_SERVER_PERSISTENCE_IDENTITY_HPP_

#include <charconv>
#include <concepts>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::server {

/// Whether `value` is 64 lowercase hex characters.
[[nodiscard]] bool IsSha256Hex(std::string_view value) noexcept;

struct DraftIdentity {
  std::string_view backend;
  std::string_view fingerprint;
  std::uint32_t max_tokens{};
};

struct IdentityField {
  std::string name;
  std::string value;
  IdentityField(std::string_view key, std::string_view text)
      : name(key), value(text) {}
  template<typename T>
    requires(std::integral<T> || std::floating_point<T>)
  IdentityField(std::string_view key, T number) : name(key) {
    char buffer[64];
    const auto result =
        std::to_chars(std::begin(buffer), std::end(buffer), number);
    if (result.ec != std::errc{})
      throw std::logic_error("invalid cache identity number");
    value.assign(buffer, result.ptr);
  }
};

void AppendLayoutIdentity(std::vector<std::uint8_t>& identity,
                          std::span<const IdentityField> fields);

struct ContinuationIdentityFields {
  std::string_view model_kind;
  std::string_view artifact_scheme;
  std::string_view artifact_fingerprint;
  std::string_view template_id;
  std::string_view template_sha256;
  std::uint32_t state_abi_version{};
  std::string_view payload_layout;
  std::uint32_t payload_version{};
  std::string_view position_policy;
  std::string_view recurrent_state;
  const void* process_instance{};
  std::vector<IdentityField> layout;
};

[[nodiscard]] std::vector<std::uint8_t> TextCompatibilityIdentity(
    const ContinuationIdentityFields&, std::optional<DraftIdentity>);

/// Request-specific salt for every prefix computed with active add-terms.
struct AddTermIdentity {
  std::string_view lora;
  std::string_view steering;
  std::string_view abliteration;
};
[[nodiscard]] std::vector<std::uint8_t> AdaptedInputIdentity(
    std::span<const std::uint8_t> input, AddTermIdentity terms);

}  // namespace gufo::server

#endif  // GUFO_SERVER_PERSISTENCE_IDENTITY_HPP_
