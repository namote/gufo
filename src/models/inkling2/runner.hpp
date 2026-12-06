#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/cache/adapter.hpp"
#include "src/cache/component_resources.hpp"
#include "src/core/adapt/lora_registry.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/speculative/draft_policy.hpp"
#include "src/core/text/text_model_runner.hpp"
#include "src/models/inkling2/dense_precision.hpp"
#include "src/models/inkling2/dspark_shape.hpp"
#include "src/models/inkling2/kvarn_layout.hpp"
#include "src/models/inkling2/state_budget.hpp"

namespace gufo::models::inkling2 {

/// What the server passes to the runner factory (upstream's
/// ext::TextRunnerOptions, as this fork's server spells its options).
struct Inkling2RunnerOptions {
  std::string model_path;
  /// The opened GGUF (with unsized tensors allowed); opened from
  /// `model_path` when null.
  std::shared_ptr<const core::GgufReader> reader;
  /// Zero: the model's native context.
  std::uint32_t max_context{0};
  /// --sessions: the state page ledger holds this many full contexts.
  std::size_t sessions{1};
  /// --kv-pool-bytes: caps the state page ledger (every session's growing
  /// K/V together); zero keeps every session at its full context. It must
  /// hold one full-context session.
  std::uint64_t kv_pool_bytes{0};
  /// --kv-cache-type: the storage of the global visits' K/V.
  KvType kv_cache_type{KvType::kFp16};
  /// --inkling-dense-precision: the BF16 dense matrices and LM head as
  /// stored, or quantized to Q8_0 at load.
  DensePrecision dense_precision{DensePrecision::kAsStored};
  /// A DSpark drafter GGUF; empty without speculative decoding.
  std::string dspark_model_path;
  /// Proposals per DSpark cycle (--draft-tokens).
  std::uint32_t max_draft_tokens{dsp::kBlock - 1};
  core::speculative::WidthMode width_mode{
      core::speculative::WidthMode::kAdaptive};
  /// The image encoder (--mmproj); empty for text only.
  std::string vision_model_path;
  /// `--lora` adapters, selectable per request (Engine::AttachLoras).
  std::vector<adapt::LoraSpec> lora;
  /// sha256 of the model and drafter artifacts when a disk cache is
  /// configured; empty otherwise (checkpoints then stay in this process).
  std::string model_artifact_fingerprint;
  std::string draft_model_artifact_fingerprint;
  /// The server's HIP component-cache backing (snapshot arenas, staging,
  /// transfer streams) for an adapter: inference_backend.cpp's
  /// CreateHipComponentCacheResources.
  std::function<std::unique_ptr<server::ComponentCacheResources>(
      std::unique_ptr<cache::Adapter>)>
      make_cache_resources;
};

/// The context to serve without --context (state_budget.hpp
/// ChooseDefaultContext) for `sessions` sessions of `reader`'s model, with or
/// without a DSpark drafter, storing the global K/V as `kv`, on the current
/// device and host.
[[nodiscard]] DefaultContext PlanDefaultContext(const core::GgufReader& reader,
                                                std::size_t sessions,
                                                bool dspark,
                                                KvType kv = KvType::kFp16);

/// Runner factory: loads the engine, the tokenizer and (optionally) the
/// DSpark drafter and the vision encoder. Returns nullptr with `*error` set
/// when the model cannot be served.
[[nodiscard]] std::shared_ptr<server::TextModelRunner> CreateInkling2TextRunner(
    const Inkling2RunnerOptions& options, std::string* error);

/// The LoRA adapters a runner from CreateInkling2TextRunner loaded; null
/// without any (or for another runner).
[[nodiscard]] std::shared_ptr<const adapt::LoraRegistry> Inkling2Loras(
    const server::TextModelRunner& runner);

}  // namespace gufo::models::inkling2
