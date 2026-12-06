#pragma once

#include "src/models/qwen3_asr/hip/transcription_runtime.hpp"
#include "src/models/qwen3_asr/loader.hpp"

namespace gufo::models::qwen3_asr {
inline constexpr media::TranscriptionFactory transcription_entry{
    "qwen3-asr-1.7b", LooksLikeQwen3Asr,
    [](const std::string& path, std::size_t context,
       std::string* error) -> media::Transcriber {
      std::shared_ptr<hip::TranscriptionHipRuntime> runtime =
          hip::TranscriptionHipRuntime::Create(path, context, error);
      if (!runtime)
        return {};
      return [runtime = std::move(runtime)](const TranscriptionRequest& request,
                                            const CancellationCheck& cancelled,
                                            TranscriptionResult* result,
                                            std::string* why) {
        return runtime->Transcribe(request, cancelled, result, why);
      };
    }};
}  // namespace gufo::models::qwen3_asr
