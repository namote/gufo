#ifndef GUFO_SERVER_PERSISTENCE_IDENTITY_HPP_
#define GUFO_SERVER_PERSISTENCE_IDENTITY_HPP_

#include <cstdint>
#include <optional>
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
  std::string_view hc_mode;
  std::string_view recurrent_state;
};

[[nodiscard]] std::vector<std::uint8_t> TextCompatibilityIdentity(
    const ContinuationIdentityFields&, std::optional<DraftIdentity>);

}  // namespace gufo::server

#endif  // GUFO_SERVER_PERSISTENCE_IDENTITY_HPP_
