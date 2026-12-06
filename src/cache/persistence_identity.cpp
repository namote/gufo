#include "src/cache/persistence_identity.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>

namespace gufo::server {

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

std::vector<std::uint8_t> TextCompatibilityIdentity(
    const ContinuationIdentityFields& fields,
    std::optional<DraftIdentity> draft) {
  if (fields.model_kind.empty() || fields.artifact_scheme.empty() ||
      !IsSha256Hex(fields.artifact_fingerprint) || fields.template_id.empty() ||
      !IsSha256Hex(fields.template_sha256) || !fields.state_abi_version ||
      fields.payload_layout.empty() || !fields.payload_version ||
      fields.position_policy.empty() || fields.hc_mode.empty() ||
      fields.recurrent_state.empty())
    throw std::invalid_argument("incomplete continuation cache identity");
  if (draft && (draft->backend.empty() || !IsSha256Hex(draft->fingerprint) ||
                !draft->max_tokens))
    throw std::invalid_argument("incomplete draft cache identity");
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v3\n"
           << "model_kind=" << fields.model_kind << '\n'
           << "artifact_id=" << fields.artifact_scheme << ':'
           << fields.artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=" << fields.template_id << '\n'
           << "chat_template_reference_sha256=" << fields.template_sha256
           << '\n'
           << "state_abi_version=" << fields.state_abi_version << '\n'
           << "payload_layout=" << fields.payload_layout << "-v"
           << fields.payload_version << '\n'
           << "position_policy=" << fields.position_policy << '\n'
           << "hc_mode=" << fields.hc_mode << '\n'
           << "recurrent_state=" << fields.recurrent_state << '\n';
  if (draft)
    identity << "draft_backend=" << draft->backend << '\n'
             << "draft_artifact_id=" << fields.artifact_scheme << ':'
             << draft->fingerprint << '\n'
             << "draft_max_tokens=" << draft->max_tokens << '\n';
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

}  // namespace gufo::server
