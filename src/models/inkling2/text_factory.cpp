#include "src/cache/persistence_identity.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/text/hip_text_runner.hpp"
#include "src/core/text/model_load.hpp"
#include "src/core/text/request_memory_budget.hpp"
#include "src/models/inkling2/config.hpp"
#include "src/models/inkling2/probe.hpp"
#include "src/models/inkling2/runner.hpp"

namespace gufo::server {

namespace inkling2_factory {
bool Open(TextModelReader reader, const TextModelSpec& requested,
          LoadedTextModel& loaded, std::string* error) {
  if (requested.benchmark) {
    SetError(error, "Inkling 2 has no standalone benchmark workload");
    return false;
  }
  auto spec = requested;
  if (spec.enable_yarn ||
      !adapt::ListAbliterationProfiles(spec.abliteration_profiles).empty()) {
    SetError(
        error,
        "this model does not support --enable-yarn or --abliteration-profiles");
    return false;
  }
  const auto precision = spec.model_options.find("inkling-dense-precision");
  const auto dense_precision =
      precision == spec.model_options.end()
          ? models::inkling2::DensePrecision::kAsStored
          : *models::inkling2::ParseDensePrecision(precision->second);
  auto max_context = spec.max_context;
  // --kv-cache-type was resolved for inkling2_loop (kvarn-k6v6 by default;
  // KVarN compresses the global visits).
  const auto kv = models::inkling2::ParseKvType(cli::KvCacheTypeName(
      spec.kv_cache_type.value_or(cli::KvCacheType::kKvarnK6V6)));
  if (!kv) {
    SetError(error, "Inkling 2 Mini does not store this --kv-cache-type");
    return false;
  }
  // --kv-pool-bytes caps the demand-mapped state page ledger every session
  // shares (CreateInkling2TextRunner refuses one that cannot hold a
  // full-context session).
  const bool use_dspark =
      spec.speculative_config.backend == TextSpeculativeBackend::kDSpark;
  if (spec.speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      !use_dspark) {
    SetError(error,
             "Inkling 2 Mini supports only DSpark speculative decoding "
             "(--speculative dspark --dspark-model)");
    return false;
  }
  if (use_dspark && spec.speculative_config.draft_model_path.empty()) {
    SetError(error, "Inkling 2 Mini DSpark decoding requires --dspark-model");
    return false;
  }
  if (use_dspark && (spec.speculative_config.max_draft_tokens == 0 ||
                     spec.speculative_config.min_draft_tokens != 1)) {
    SetError(error,
             "Inkling 2 Mini DSpark drafts adaptively; it needs a positive "
             "draft limit and --min-draft-tokens 1");
    return false;
  }
  if (spec.session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  std::string why;
  if (!models::inkling2::ProbeInkling2Gguf(*reader, &why)) {
    SetError(error, "Unsupported Inkling 2 Mini GGUF: " + why);
    return false;
  }
  // Session K/V rows are demand-mapped:
  // without --context the default is the native context when the host holds
  // one session's full context above its floor after the weights and every
  // session's fixed state, else a smaller one (262,144 when state is
  // allocated whole). An explicit --context is honoured up to the native
  // context.
  const std::uint32_t native_context =
      models::inkling2::Inkling2Config{}.n_ctx_train;
  if (max_context > native_context) {
    SetError(error, "--context " + std::to_string(max_context) +
                        " exceeds Inkling 2 Mini's native context " +
                        std::to_string(native_context));
    return false;
  }
  if (max_context == 0) {
    const auto chosen = models::inkling2::PlanDefaultContext(
        *reader, spec.session_count, use_dspark, *kv);
    max_context = std::min(chosen.context, native_context);
    Logger::Info("loader",
                 "event=inkling2_default_context context=" +
                     std::to_string(max_context) +
                     " native_context=" + std::to_string(native_context) +
                     " reason=" + chosen.reason);
  }
  if (DiskCacheEnabled(spec.disk_cache_config) &&
      spec.disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact("Inkling 2 Mini", *reader,
                           &spec.disk_cache_config.model_artifact_fingerprint,
                           error))
    return false;
  if (DiskCacheEnabled(spec.disk_cache_config) && use_dspark &&
      spec.disk_cache_config.draft_model_artifact_fingerprint.empty()) {
    // As upstream: the drafter is opened with unsized tensors allowed, for
    // this artifact only.
    std::string open_error;
    const auto draft = core::GgufReader::OpenFile(
        spec.speculative_config.draft_model_path, &open_error,
        core::GgufOpenOptions{.allow_unsized_tensors = true});
    if (draft == nullptr) {
      SetError(error,
               "Failed to open DSpark model for fingerprinting: " + open_error);
      return false;
    }
    if (!FingerprintArtifact(
            "DSpark", *draft,
            &spec.disk_cache_config.draft_model_artifact_fingerprint, error))
      return false;
  }
  if (DiskCacheEnabled(spec.disk_cache_config) &&
      (!IsSha256Hex(spec.disk_cache_config.model_artifact_fingerprint) ||
       (use_dspark &&
        !IsSha256Hex(
            spec.disk_cache_config.draft_model_artifact_fingerprint)) ||
       spec.disk_cache_config.capacity_bytes == 0)) {
    SetError(error,
             "Inkling 2 Mini persistent disk cache configuration is "
             "invalid");
    return false;
  }
  try {
    auto runner = models::inkling2::CreateInkling2TextRunner(
        models::inkling2::Inkling2RunnerOptions{
            .model_path = spec.path,
            .reader = reader,
            .max_context = max_context,
            .sessions = spec.session_count,
            .kv_pool_bytes = spec.kv_pool_bytes,
            .kv_cache_type = *kv,
            .dense_precision = dense_precision,
            .dspark_model_path = use_dspark
                                     ? spec.speculative_config.draft_model_path
                                     : std::string{},
            .max_draft_tokens = spec.speculative_config.max_draft_tokens,
            .width_mode = spec.speculative_config.width_mode,
            .vision_model_path = spec.vision_model_path,
            .lora = spec.lora,
            .model_artifact_fingerprint =
                DiskCacheEnabled(spec.disk_cache_config)
                    ? spec.disk_cache_config.model_artifact_fingerprint
                    : std::string{},
            .draft_model_artifact_fingerprint =
                DiskCacheEnabled(spec.disk_cache_config)
                    ? spec.disk_cache_config.draft_model_artifact_fingerprint
                    : std::string{},
            .make_cache_resources =
                [](std::unique_ptr<cache::Adapter> adapter) {
                  return CreateHipComponentCacheResources(std::move(adapter));
                },
        },
        &why);
    if (runner == nullptr) {
      SetError(error, "Failed to create Inkling 2 Mini model: " + why);
      return false;
    }
    // The official generation config: temperature 1, no truncation; values
    // the command line or the request supply still win.
    loaded.preset = sampling::TextModelPreset::kInkling2;
    loaded.supports_images = !spec.vision_model_path.empty();
    // Sampled DSpark verification applies typical acceptance; without
    // batched verification the runner decodes plainly and never relaxes.
    loaded.supports_typical_acceptance =
        use_dspark && runner->Descriptor().capabilities.multi_token_decode;
    loaded.loras = models::inkling2::Inkling2Loras(*runner);
    loaded.runner = std::move(runner);
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}
}  // namespace inkling2_factory

}  // namespace gufo::server
