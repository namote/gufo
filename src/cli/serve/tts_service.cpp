#include "src/cli/serve/tts_service.hpp"

#include <algorithm>
#include <optional>
#include <utility>
#include <vector>

#include "src/core/cancellable_gate.hpp"

namespace gufo::server {
struct TtsService::Impl {
  explicit Impl(TtsServiceOptions supplied) : options(std::move(supplied)) {
    media::SpeechVoices voices{options.variant, options.model_id,
                               std::move(options.voices)};
    const auto entries = media::SynthesisEntries();
    const auto factory = std::ranges::find_if(entries, [&](const auto& entry) {
      return entry.describe(options.model_root, options.validate_model, voices);
    });
    if (factory == entries.end()) {
      initialization_error = "no supported speech synthesis model at " +
                             options.model_root.string();
      return;
    }
    options.variant = voices.variant;
    options.model_id = std::move(voices.model_id);
    options.voices = std::move(voices.voices);
    // Presets carry reference audio, which only the Base checkpoint consumes:
    // CustomVoice selects a trained speaker embedding and VoiceDesign is
    // driven by `instruct`, so neither has anything to apply them to.
    if (!options.voice_presets.empty() &&
        options.variant != media::ModelVariant::kBase) {
      initialization_error =
          "voice presets require a Qwen3-TTS Base checkpoint";
      return;
    }
    for (const auto& [name, unused] : options.voice_presets) {
      (void)unused;
      if (std::ranges::find(options.voices, name) == options.voices.end()) {
        options.voices.push_back(name);
      }
    }
    if (!options.runner) {
      options.runner =
          factory->open(options.model_root, options.native_context_tokens,
                        options.variant, &initialization_error);
      if (!options.runner)
        return;
    }
    std::ranges::sort(options.voices);
    ready = true;
  }

  TtsServiceOptions options;
  std::string initialization_error;
  core::CancellableGate generation_gate;
  bool ready{false};
};

TtsService::TtsService(TtsServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

TtsService::~TtsService() = default;

bool TtsService::ready() const noexcept {
  return impl_->ready;
}

std::string TtsService::initialization_error() const {
  return impl_->initialization_error;
}

std::string TtsService::model_id() const {
  return impl_->options.model_id;
}

std::string TtsService::backend_name() const {
  return "native-hip";
}

std::vector<std::string> TtsService::voices() const {
  return impl_->options.voices;
}

const TtsVoicePreset* TtsService::voice_preset(const std::string& name) const {
  const auto found = impl_->options.voice_presets.find(name);
  return found == impl_->options.voice_presets.end() ? nullptr : &found->second;
}

media::ModelVariant TtsService::variant() const noexcept {
  return impl_->options.variant;
}

bool TtsService::Synthesize(const media::SynthesisRequest& request,
                            const media::CancellationCheck& is_cancelled,
                            media::SynthesisResult* result,
                            std::string* error) {
  if (!impl_->ready) {
    if (error != nullptr) {
      *error = impl_->initialization_error;
    }
    return false;
  }
  auto lease = impl_->generation_gate.Acquire(is_cancelled, error);
  if (!lease) {
    if (result)
      *result = {};
    return false;
  }
  return impl_->options.runner(request, is_cancelled, result, error);
}

}  // namespace gufo::server
