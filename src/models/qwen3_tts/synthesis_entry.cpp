#include "src/models/qwen3_tts/synthesis_entry.hpp"

#include "src/core/media/synthesis.hpp"
#include "src/models/qwen3_tts/config.hpp"
#include "src/models/qwen3_tts/hip/synthesis_runtime.hpp"

namespace gufo::models::qwen3_tts {
namespace {
std::string ModelId(ModelVariant variant) {
  switch (variant) {
    case ModelVariant::kBase:
      return "qwen3-tts-12hz-1.7b-base";
    case ModelVariant::kVoiceDesign:
      return "qwen3-tts-12hz-1.7b-voice-design";
    case ModelVariant::kCustomVoice:
      return "qwen3-tts-12hz-1.7b-customvoice";
    case ModelVariant::kUnsupported:
      break;
  }
  return {};
}

bool Describe(const std::filesystem::path& path, bool validate,
              media::SpeechVoices& options) {
  std::optional<ModelConfig> config;
  if (validate) {
    config = LoadModelConfigFromPath(path.string());
    if (!config.has_value() || !IsSupportedModelConfig(*config)) {
      return false;
    }
    options.variant = config->variant;
    if (options.voices.empty() &&
        options.variant == ModelVariant::kCustomVoice) {
      for (const auto& [name, unused] : config->talker.spk_id) {
        (void)unused;
        options.voices.push_back(name);
      }
    }
  }
  if (options.model_id.empty()) {
    options.model_id = ModelId(options.variant);
  }
  if (options.voices.empty()) {
    if (options.variant == ModelVariant::kVoiceDesign) {
      options.voices.push_back("voice-design");
    } else if (options.variant == ModelVariant::kBase) {
      options.voices.push_back("voice-clone");
    }
  }
  return true;
}
media::Synthesizer Open(const std::filesystem::path& path, std::size_t context,
                        ModelVariant variant, std::string* error) {
  std::shared_ptr<hip::SynthesisHipRuntime> runtime =
      hip::SynthesisHipRuntime::Create(path.string(), context, variant, error);
  if (!runtime)
    return {};
  return [runtime = std::move(runtime)](const SynthesisRequest& request,
                                        const CancellationCheck& cancelled,
                                        SynthesisResult* result,
                                        std::string* why) {
    return runtime->Generate(request, cancelled, result, why);
  };
}
}  // namespace
const media::SynthesisFactory synthesis_entry{Describe, Open};
}  // namespace gufo::models::qwen3_tts
