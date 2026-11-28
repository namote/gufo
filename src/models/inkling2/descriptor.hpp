// The server-facing descriptor of the Inkling 2 Mini runner, host-only so a
// CPU test can check that the server accepts it (see
// tests/descriptor_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/text_model_runner.hpp"

namespace gufo::models::inkling2 {

/// Upstream's ABI plus this fork's checkpoint layout (window rings as private
/// state, state_layout.hpp), so neither reads the other's checkpoints.
inline constexpr std::string_view kStateAbi =
    "inkling2-hip-m2-v2+private-windows";
inline constexpr std::string_view kModelId = "inkling-2-mini";

/// `batch_capable`: Engine::batch_capable(); `max_batch`:
/// Engine::kMaxDecodeBatch. `identity` empty: no persistence (no disk cache).
[[nodiscard]] inline server::TextRunnerDescriptor Inkling2Descriptor(
    std::uint32_t max_context, bool batch_capable, std::size_t max_batch,
    std::vector<std::uint8_t> identity) {
  server::TextRunnerDescriptor d;
  d.model_id = std::string(kModelId);
  d.state_abi = std::string(kStateAbi);
  d.max_context = max_context;
  d.kv_cache_type = "fp16";
  d.kv_layout_version = 1;
  auto& c = d.capabilities;
  c.incremental_prefill = true;
  // Checkpoints are the component cache's (captures through the lease), as
  // for Flash-Next: snapshot and fork describe that path.
  c.snapshot = true;
  c.fork = true;
  c.final_token_advance_required = false;
  c.incremental_text_is_exact = true;  // the streamed pieces are the text
  // A lone decoding request runs DecodeStep (with DSpark several tokens a
  // step); concurrent ones keep batched one-token steps.
  c.multi_token_decode = batch_capable;
  c.batched_multi_token_decode = batch_capable;
  c.batched_multi_token_decode_max_width = max_batch;
  c.prefix_reuse = true;
  c.in_pass_checkpoint = true;
  // A completed prefill step leaves the session at its frontier (the step's
  // pass finishes once cancellation is cleared), so a cancelled request may
  // keep it.
  c.partial_prefill_retention = true;
  if (!identity.empty())
    d.persistence = server::TextRunnerPersistenceDescriptor{
        .compatibility_identity = std::move(identity), .payload_version = 1};
  return d;
}

}  // namespace gufo::models::inkling2
