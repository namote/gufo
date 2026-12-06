#include "src/cli/serve/asr_service.hpp"

#include <optional>
#include <utility>

#include "src/core/cancellable_gate.hpp"

namespace gufo::server {

struct AsrService::Impl {
  explicit Impl(AsrServiceOptions supplied) : options(std::move(supplied)) {
    const auto* factory = media::FindTranscriptionFactory(
        options.model_root, options.validate_model, &initialization_error);
    if (!factory)
      return;
    if (options.model_id.empty())
      options.model_id = factory->model_id;
    if (!options.runner) {
      options.runner =
          factory->open(options.model_root.string(),
                        options.native_context_tokens, &initialization_error);
      if (!options.runner)
        return;
      native_runtime = true;
    }
    ready = true;
  }

  AsrServiceOptions options;
  bool native_runtime{};
  std::string initialization_error;
  core::CancellableGate transcription_gate;
  bool ready{false};
};

AsrService::AsrService(AsrServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

AsrService::~AsrService() = default;

bool AsrService::ready() const noexcept {
  return impl_->ready;
}

std::string AsrService::initialization_error() const {
  return impl_->initialization_error;
}

std::string AsrService::model_id() const {
  return impl_->options.model_id;
}

std::string AsrService::backend_name() const {
  return "native-hip";
}

bool AsrService::Transcribe(const media::TranscriptionRequest& request,
                            const media::CancellationCheck& is_cancelled,
                            media::TranscriptionResult* result,
                            std::string* error) {
  if (!impl_->ready) {
    if (error != nullptr) {
      *error = impl_->initialization_error;
    }
    return false;
  }
  // Native inference manages admission per chunk, allowing other requests'
  // frontend work to proceed while the GPU is occupied.
  if (impl_->native_runtime)
    return impl_->options.runner(request, is_cancelled, result, error);
  auto lease = impl_->transcription_gate.Acquire(is_cancelled, error);
  if (!lease) {
    if (result)
      *result = {};
    return false;
  }
  return impl_->options.runner(request, is_cancelled, result, error);
}

}  // namespace gufo::server
