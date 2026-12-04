#ifndef GUFO_SERVER_PERSISTENCE_IDENTITY_HPP_
#define GUFO_SERVER_PERSISTENCE_IDENTITY_HPP_

#include <cstdint>
#include <string_view>
#include <vector>

#include "src/models/qwen/chat_template.hpp"

namespace gufo::server {

/// Whether `value` is 64 lowercase hex characters.
[[nodiscard]] bool IsSha256Hex(std::string_view value) noexcept;

/// The canonical disk-cache compatibility identity of a Flash-Next server.
/// `device_code_sha256` is core::ExecutableDeviceCodeSha256(): a kernel
/// change invalidates retained disk states without a payload version bump,
/// while host-only C++ changes keep them (see that function for HIP sources).
/// Empty records the device code as unknown (no embedded code objects).
/// `hc_mode` is the loaded HyperConnection mode (`--hc-mode`); each mode
/// computes different states, so none restores into another.
/// `recurrent_state` is the recurrent state storage (`--recurrent-state`,
/// fp32 or fp16): its payloads differ in size and value. fp32 adds nothing,
/// keeping the identity of checkpoints written before the option.
/// `chat_family` names the compiled prompt formatter: Qwen4 states carry their
/// own model kind and template id, so they never mix with Qwen3.8 ones, and
/// the Qwen3.8 identity stays byte for byte what it was.
[[nodiscard]] std::vector<std::uint8_t> QwenFlashNextCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view mtp_fingerprint,
    bool has_mtp, std::uint32_t max_context, std::uint32_t max_draft_tokens,
    std::uint32_t decode_concurrency, std::string_view position_policy,
    bool native, std::uint32_t payload_version,
    std::string_view device_code_sha256, std::string_view hc_mode,
    std::string_view recurrent_state,
    tokenization::ChatTemplateFamily chat_family =
        tokenization::ChatTemplateFamily::kQwen38);

}  // namespace gufo::server

#endif  // GUFO_SERVER_PERSISTENCE_IDENTITY_HPP_
