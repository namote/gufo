#include "src/cache/persistence_identity.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>

#include "src/core/crypto/sha256.hpp"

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
      (fields.artifact_fingerprint.empty()
           ? !fields.process_instance
           : !IsSha256Hex(fields.artifact_fingerprint)) ||
      fields.template_id.empty() || !IsSha256Hex(fields.template_sha256) ||
      !fields.state_abi_version || fields.payload_layout.empty() ||
      !fields.payload_version || fields.position_policy.empty() ||
      fields.recurrent_state.empty())
    throw std::invalid_argument("incomplete continuation cache identity");
  if (draft &&
      (draft->backend.empty() ||
       (draft->fingerprint.empty() ? !fields.artifact_fingerprint.empty()
                                   : !IsSha256Hex(draft->fingerprint)) ||
       !draft->max_tokens))
    throw std::invalid_argument("incomplete draft cache identity");
  std::ostringstream identity;
  identity.imbue(std::locale::classic());
  identity << "schema=gufo-text-continuation-v4\n"
           << "model_kind=" << fields.model_kind << '\n'
           << "artifact_id=";
  if (fields.artifact_fingerprint.empty())
    identity << "process:" << fields.process_instance;
  else
    identity << fields.artifact_scheme << ':' << fields.artifact_fingerprint;
  identity << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=" << fields.template_id << '\n'
           << "chat_template_reference_sha256=" << fields.template_sha256
           << '\n'
           << "state_abi_version=" << fields.state_abi_version << '\n'
           << "payload_layout=" << fields.payload_layout << "-v"
           << fields.payload_version << '\n'
           << "position_policy=" << fields.position_policy << '\n'
           << "recurrent_state=" << fields.recurrent_state << '\n';
  if (draft)
    identity << "draft_backend=" << draft->backend << '\n'
             << "draft_artifact_id=" << fields.artifact_scheme << ':'
             << draft->fingerprint << '\n'
             << "draft_max_tokens=" << draft->max_tokens << '\n';
  const std::string canonical = identity.str();
  std::vector<std::uint8_t> key(canonical.begin(), canonical.end());
  AppendLayoutIdentity(key, fields.layout);
  return key;
}

void AppendLayoutIdentity(std::vector<std::uint8_t>& identity,
                          std::span<const IdentityField> fields) {
  for (const auto& field : fields) {
    if (field.name.empty() || field.value.empty())
      throw std::invalid_argument("incomplete cache layout field");
    const auto encoded = "layout." + std::to_string(field.name.size()) + ":" +
                         field.name + "=" + std::to_string(field.value.size()) +
                         ":" + field.value + "\n";
    identity.insert(identity.end(), encoded.begin(), encoded.end());
  }
}

std::vector<std::uint8_t> AdaptedInputIdentity(
    std::span<const std::uint8_t> input, AddTermIdentity terms) {
  if (terms.lora.empty() && terms.steering.empty() &&
      terms.abliteration.empty())
    return {input.begin(), input.end()};
  crypto::Sha256Hasher hash;
  const auto feed = [&](std::string_view field) {
    std::uint8_t length[8];
    auto size = static_cast<std::uint64_t>(field.size());
    for (auto& byte : length) {
      byte = static_cast<std::uint8_t>(size);
      size >>= 8;
    }
    hash.Update(length);
    hash.Update(
        {reinterpret_cast<const std::uint8_t*>(field.data()), field.size()});
  };
  feed("gufo-text-add-terms-v1");
  feed(terms.lora);
  feed(terms.steering);
  feed(terms.abliteration);
  hash.Update(input);
  const auto digest = hash.Finish();
  return {digest.begin(), digest.end()};
}
}  // namespace gufo::server
