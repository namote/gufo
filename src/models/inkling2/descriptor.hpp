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
#include "src/models/inkling2/kvarn_layout.hpp"

namespace gufo::models::inkling2 {

/// Upstream's ABI plus this fork's checkpoint layout (window rings as private
/// state, state_layout.hpp), so neither reads the other's checkpoints.
inline constexpr std::string_view kStateAbi =
    "inkling2-hip-m2-v2+private-windows";
inline constexpr std::string_view kModelId = "inkling-2-mini";

/// The state ABI of sessions storing the global visits' K/V as `kv`: KVarN
/// adds its type (plan/inkling2/I5-DESIGN.md §2.3).
[[nodiscard]] inline std::string Inkling2StateAbi(KvType kv) {
  std::string abi(kStateAbi);
  if (IsKvarn(kv))
    abi += "+" + std::string(KvTypeName(kv));
  return abi;
}

/// The KV line of the cache identity (runner.cpp BuildIdentity): fp16 keeps
/// its old spelling, so fp16 checkpoints stay valid.
[[nodiscard]] inline std::string Inkling2KvIdentity(KvType kv) {
  if (!IsKvarn(kv))
    return "kv_dtype=f16";
  const auto f = KvarnFormatOf(kv);
  return "kv_dtype=" + std::string(KvTypeName(kv)) + " kvarn_record=pair256:k" +
         std::to_string(f.key_bits) + "v" + std::to_string(f.value_bits) +
         (f.order == hip::KvarnValueOrder::kTokenMajor ? ":token"
                                                       : ":channel") +
         " group:" + std::to_string(hip::kKvarnGroupTokens) +
         " ring:" + std::to_string(hip::kKvarnTailRingTokens) + " plane:f16";
}

/// `batch_capable`: Engine::batch_capable(); `max_batch`:
/// Engine::kMaxDecodeBatch. `identity` empty: no persistence (no disk cache).
[[nodiscard]] inline server::TextRunnerDescriptor Inkling2Descriptor(
    std::uint32_t max_context, bool batch_capable, std::size_t max_batch,
    std::vector<std::uint8_t> identity, KvType kv = KvType::kFp16) {
  server::TextRunnerDescriptor d;
  d.model_id = std::string(kModelId);
  d.state_abi = Inkling2StateAbi(kv);
  d.max_context = max_context;
  d.kv_cache_type = std::string(KvTypeName(kv));
  d.kv_layout_version = IsKvarn(kv) ? 2 : 1;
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
