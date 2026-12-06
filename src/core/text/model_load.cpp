#include "src/core/text/model_load.hpp"

#include <chrono>
#include <iomanip>
#include <sstream>

#include "src/core/logging.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/text/model_artifact.hpp"

namespace gufo::server {

/// Derives the content identity that keys persistent continuations for one
/// GGUF artifact. Full digests are cached by the open file metadata.
bool FingerprintArtifact(std::string_view label, const core::GgufReader& reader,
                         std::string* fingerprint, std::string* error,
                         std::string (*digest)(const core::GgufReader&)) {
  const auto start = std::chrono::steady_clock::now();
  Logger::Info("loader", "event=load_phase phase=artifact_identity model=" +
                             std::string(label));
  try {
    *fingerprint = digest(reader);
  } catch (const std::exception& exception) {
    SetError(error, std::string("Failed to fingerprint ") + std::string(label) +
                        " GGUF: " + exception.what());
    return false;
  }
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
  std::ostringstream message;
  message << "Fingerprinted " << label << " artifact ("
          << (reader.GetMetadataBool(quant::exl3::kNativeKey).value_or(false)
                  ? core::kNativeIdentityScheme
                  : core::kGgufIdentityScheme)
          << ", " << reader.GetTensorCount() << " tensors) in " << std::fixed
          << std::setprecision(0) << elapsed_ms << " ms";
  Logger::Info("engine", message.str());
  return true;
}

bool LoadTextModel(const TextModelSpec& requested, LoadedTextModel& loaded,
                   std::string* error) {
  std::string why;
  if (requested.standalone && requested.lora.size() > adapt::kMaxSessionLoras) {
    SetError(error, "requested LoRA stack exceeds " +
                        std::to_string(adapt::kMaxSessionLoras) + " adapters");
    return false;
  }
  auto reader = cli::OpenModelArtifact(requested.path, &why);
  if (!reader) {
    auto unsized = core::GgufReader::OpenFile(requested.path, nullptr,
                                              {.allow_unsized_tensors = true});
    if (unsized) {
      auto* entry = FindTextModelFactory(
          unsized->GetMetadataString("general.architecture").value_or(""));
      if (entry && entry->allow_unsized)
        reader = std::move(unsized);
    }
  }
  if (!reader) {
    SetError(error, "Failed to open model: " + why);
    return false;
  }
  const auto arch =
      reader->GetMetadataString("general.architecture").value_or("");
  const auto* entry = FindTextModelFactory(arch);
  if (!entry) {
    SetError(error,
             "Unsupported text model architecture: " + std::string(arch));
    return false;
  }
  for (const auto& [key, value] : requested.model_options) {
    auto option = std::ranges::find_if(
        entry->options, [&](const auto& o) { return o.flag.substr(2) == key; });
    if (option == entry->options.end()) {
      SetError(error, "--" + key + " does not apply to " +
                          std::string(entry->storage.name));
      return false;
    }
    if (!option->accepts(value)) {
      SetError(error, std::string(option->invalid_value));
      return false;
    }
  }
  if (requested.cpu) {
    if (!entry->load_cpu) {
      SetError(error,
               std::string(entry->storage.name) + " requires the ROCm backend");
      return false;
    }
    return entry->load_cpu(std::move(reader), requested, loaded, error);
  }
  if (!entry->load) {
    SetError(error, "this text model requires a HIP build");
    return false;
  }
  auto spec = requested;
  cli::RecurrentStateType recurrent;
  if (!cli::ResolveKvCacheType(arch, requested.kv_cache_type,
                               &spec.kv_cache_type, error) ||
      !cli::ResolveRecurrentState(arch, requested.recurrent_state, &recurrent,
                                  error))
    return false;
  spec.recurrent_state = recurrent;
  const auto native =
      reader->GetMetadataUint64(std::string(arch) + ".context_length")
          .value_or(0);
  if (!spec.max_context &&
      (native < 2 || native > std::numeric_limits<std::uint32_t>::max())) {
    SetError(error,
             "GGUF has no valid native context length; specify --context");
    return false;
  }
  return entry->load(std::move(reader), spec, loaded, error);
}

}  // namespace gufo::server
